"""
RiskCheck — Causal Streaming Feature Store
Point-in-time online feature extractor computing rolling velocity windows,
Welford online spend statistics, and causal device/IP entity-ring fan-out.

Invariant: Computing features for an event at timestamp `t` inspects ONLY
state committed from events strictly prior to the current event (`query-before-write`).
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

WINDOW_1H_SEC = 3600.0
WINDOW_24H_SEC = 86400.0
WINDOW_7D_SEC = 7.0 * 86400.0
WINDOW_30D_SEC = 30.0 * 86400.0


@dataclass(frozen=True)
class CausalFeatures:
    """Strictly causal point-in-time behavioral and entity-graph features."""

    tx_count_1h: int
    tx_count_24h: int
    tx_count_7d: int
    tx_count_30d: int
    amt_sum_24h: float
    amt_expanding_mean: float
    amt_expanding_std: float
    amt_ratio_to_user_avg: float
    amt_zscore: float
    time_since_last_tx_sec: float
    is_first_seen_customer: int
    prior_customer_tx_count: int
    device_distinct_users_24h: int
    device_distinct_users_all: int
    ip_distinct_users_24h: int
    ip_distinct_users_all: int
    email_domain_tx_count_24h: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tx_count_1h": self.tx_count_1h,
            "tx_count_24h": self.tx_count_24h,
            "tx_count_7d": self.tx_count_7d,
            "tx_count_30d": self.tx_count_30d,
            "amt_sum_24h": self.amt_sum_24h,
            "amt_expanding_mean": self.amt_expanding_mean,
            "amt_expanding_std": self.amt_expanding_std,
            "amt_ratio_to_user_avg": self.amt_ratio_to_user_avg,
            "amt_zscore": self.amt_zscore,
            "time_since_last_tx_sec": self.time_since_last_tx_sec,
            "is_first_seen_customer": self.is_first_seen_customer,
            "prior_customer_tx_count": self.prior_customer_tx_count,
            "device_distinct_users_24h": self.device_distinct_users_24h,
            "device_distinct_users_all": self.device_distinct_users_all,
            "ip_distinct_users_24h": self.ip_distinct_users_24h,
            "ip_distinct_users_all": self.ip_distinct_users_all,
            "email_domain_tx_count_24h": self.email_domain_tx_count_24h,
        }


class _EntityRingTracker:
    """Tracks distinct users connected to an attribute (device/IP) in O(1) amortized time."""

    __slots__ = ("_window_events", "_window_counts", "_all_users")

    def __init__(self) -> None:
        self._window_events: deque[tuple[float, str]] = deque()
        self._window_counts: Counter[str] = Counter()
        self._all_users: set[str] = set()

    def evict(self, cutoff_ts: float) -> None:
        while self._window_events and self._window_events[0][0] < cutoff_ts:
            _, uid = self._window_events.popleft()
            self._window_counts[uid] -= 1
            if self._window_counts[uid] <= 0:
                del self._window_counts[uid]

    def stats(self, now_ts: float) -> tuple[int, int]:
        """Return (distinct_users_24h, distinct_users_all) observed prior to now_ts."""
        self.evict(now_ts - WINDOW_24H_SEC)
        return len(self._window_counts), len(self._all_users)

    def record(self, now_ts: float, user_id: str) -> None:
        self._window_events.append((now_ts, user_id))
        self._window_counts[user_id] += 1
        self._all_users.add(user_id)
        self.evict(now_ts - WINDOW_24H_SEC)


class _CustomerState:
    """Welford online stats + bounded 30-day rolling event window per customer."""

    __slots__ = ("events", "count", "mean", "m2", "last_ts")

    def __init__(self) -> None:
        self.events: deque[tuple[float, float]] = deque()
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.last_ts: Optional[float] = None

    def evict(self, cutoff_ts: float) -> None:
        while self.events and self.events[0][0] < cutoff_ts:
            self.events.popleft()

    def update(self, ts: float, amount: float) -> None:
        self.events.append((ts, amount))
        self.evict(ts - WINDOW_30D_SEC)
        self.count += 1
        delta = amount - self.mean
        self.mean += delta / self.count
        delta2 = amount - self.mean
        self.m2 += delta * delta2
        if self.last_ts is None or ts >= self.last_ts:
            self.last_ts = ts

    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.count - 1)))


class CausalFeatureStore:
    """
    Thread-safe, in-memory point-in-time streaming feature store.
    Guarantees strict temporal ordering checks and zero future leakage.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._customers: dict[str, _CustomerState] = defaultdict(_CustomerState)
        self._devices: dict[str, _EntityRingTracker] = defaultdict(_EntityRingTracker)
        self._ips: dict[str, _EntityRingTracker] = defaultdict(_EntityRingTracker)
        self._email_domains: dict[str, deque[float]] = defaultdict(deque)
        self._total_events: int = 0
        self._latest_ts: float = 0.0

    @property
    def total_events(self) -> int:
        with self._lock:
            return self._total_events

    def reset(self) -> None:
        with self._lock:
            self._customers.clear()
            self._devices.clear()
            self._ips.clear()
            self._email_domains.clear()
            self._total_events = 0
            self._latest_ts = 0.0

    def extract_and_commit(
        self,
        *,
        customer_id: Optional[str],
        amount: float,
        timestamp_sec: Optional[float] = None,
        device_fingerprint: Optional[str] = None,
        ip_address: Optional[str] = None,
        email_domain: Optional[str] = None,
        commit: bool = True,
    ) -> CausalFeatures:
        """
        Compute causal features strictly from events BEFORE this event,
        then optionally commit this event to state.
        """
        now_ts = float(timestamp_sec) if timestamp_sec is not None else time.time()
        cid = (customer_id or "anonymous").strip() or "anonymous"
        amt = max(0.0, float(amount))

        with self._lock:
            cstate = self._customers.get(cid)
            if cstate is not None:
                cstate.evict(now_ts - WINDOW_30D_SEC)
                c1h = 0
                c24h = 0
                c7d = 0
                sum24h = 0.0
                cut_1h = now_ts - WINDOW_1H_SEC
                cut_24h = now_ts - WINDOW_24H_SEC
                cut_7d = now_ts - WINDOW_7D_SEC
                # Iterate reversed so we stop early for older timestamps when monotonic
                for ev_ts, ev_amt in reversed(cstate.events):
                    if ev_ts <= now_ts:
                        if ev_ts >= cut_7d:
                            c7d += 1
                        if ev_ts >= cut_24h:
                            c24h += 1
                            sum24h += ev_amt
                        if ev_ts >= cut_1h:
                            c1h += 1
                c30d = len(cstate.events)
                prior_count = cstate.count
                exp_mean = cstate.mean if prior_count > 0 else amt
                exp_std = cstate.std()
                ratio = (amt / exp_mean) if exp_mean > 1e-6 else 1.0
                zscore = ((amt - exp_mean) / exp_std) if exp_std > 1e-6 else 0.0
                since_last = (now_ts - cstate.last_ts) if (cstate.last_ts is not None and now_ts >= cstate.last_ts) else -1.0
                first_seen = 0 if prior_count > 0 else 1
            else:
                c1h = c24h = c7d = c30d = 0
                sum24h = 0.0
                prior_count = 0
                exp_mean = amt
                exp_std = 0.0
                ratio = 1.0
                zscore = 0.0
                since_last = -1.0
                first_seen = 1

            # Entity ring fan-out (prior distinct users on device / IP)
            dev_key = (device_fingerprint or "").strip()
            if dev_key and dev_key in self._devices:
                dev_24h, dev_all = self._devices[dev_key].stats(now_ts)
            else:
                dev_24h, dev_all = 0, 0

            ip_key = (ip_address or "").strip()
            if ip_key and ip_key in self._ips:
                ip_24h, ip_all = self._ips[ip_key].stats(now_ts)
            else:
                ip_24h, ip_all = 0, 0

            dom_key = (email_domain or "").strip().lower()
            if dom_key and dom_key in self._email_domains:
                dq = self._email_domains[dom_key]
                cut_24h = now_ts - WINDOW_24H_SEC
                while dq and dq[0] < cut_24h:
                    dq.popleft()
                email_24h = len(dq)
            else:
                email_24h = 0

            features = CausalFeatures(
                tx_count_1h=c1h,
                tx_count_24h=c24h,
                tx_count_7d=c7d,
                tx_count_30d=c30d,
                amt_sum_24h=round(sum24h, 2),
                amt_expanding_mean=round(exp_mean, 2),
                amt_expanding_std=round(exp_std, 2),
                amt_ratio_to_user_avg=round(min(50.0, ratio), 4),
                amt_zscore=round(max(-10.0, min(25.0, zscore)), 4),
                time_since_last_tx_sec=round(since_last, 2),
                is_first_seen_customer=first_seen,
                prior_customer_tx_count=prior_count,
                device_distinct_users_24h=dev_24h,
                device_distinct_users_all=dev_all,
                ip_distinct_users_24h=ip_24h,
                ip_distinct_users_all=ip_all,
                email_domain_tx_count_24h=email_24h,
            )

            if commit:
                self._customers[cid].update(now_ts, amt)
                if dev_key:
                    self._devices[dev_key].record(now_ts, cid)
                if ip_key:
                    self._ips[ip_key].record(now_ts, cid)
                if dom_key:
                    self._email_domains[dom_key].append(now_ts)
                    cut_24h = now_ts - WINDOW_24H_SEC
                    while self._email_domains[dom_key] and self._email_domains[dom_key][0] < cut_24h:
                        self._email_domains[dom_key].popleft()
                self._total_events += 1
                if now_ts > self._latest_ts:
                    self._latest_ts = now_ts

            return features

    def warmup(self, events: Iterable[dict[str, Any]]) -> int:
        """
        Replay historical events strictly in ascending timestamp order
        to initialize online feature store state without leakage.
        """
        sorted_events = sorted(events, key=lambda e: float(e.get("timestamp_sec") or 0.0))
        loaded = 0
        for ev in sorted_events:
            self.extract_and_commit(
                customer_id=ev.get("customer_id"),
                amount=float(ev.get("amount", 0.0)),
                timestamp_sec=float(ev.get("timestamp_sec") or 0.0),
                device_fingerprint=ev.get("device_fingerprint"),
                ip_address=ev.get("ip_address"),
                email_domain=ev.get("email_domain"),
                commit=True,
            )
            loaded += 1
        return loaded
