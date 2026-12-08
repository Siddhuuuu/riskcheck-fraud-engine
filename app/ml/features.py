"""
RiskCheck — Vectorized Causal Feature Engineering & Train-Only Bayesian Encoders
Builds strictly point-in-time historical aggregations matching CausalFeatureStore semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.config import HIGH_RISK_CATEGORIES


def compute_vectorized_causal_entity_stats(
    df_sorted: pd.DataFrame,
    entity_col: str,
    time_col: str,
    amt_col: str,
    prefix: str,
    windows_sec: Tuple[float, ...] = (3600.0, 86400.0),
) -> pd.DataFrame:
    """
    Compute strictly causal (prior-only) sliding-window velocity and expanding spend stats
    in O(N log N) time on a chronologically sorted DataFrame.
    Guarantees row i ONLY observes rows j < i with identical entity_col.
    """
    n = len(df_sorted)
    ts_all = df_sorted[time_col].to_numpy(dtype=np.float64)
    amt_all = df_sorted[amt_col].fillna(0.0).to_numpy(dtype=np.float64)
    entities = df_sorted[entity_col].fillna("__MISSING__").astype(str).to_numpy()

    out = {}
    cnt_arrays = {w: np.zeros(n, dtype=np.int32) for w in windows_sec}
    sum_24h = np.zeros(n, dtype=np.float64)
    prior_cnt = np.zeros(n, dtype=np.int32)
    prior_mean = np.copy(amt_all)
    amt_ratio = np.ones(n, dtype=np.float64)
    amt_zscore = np.zeros(n, dtype=np.float64)
    time_since_last = np.full(n, -1.0, dtype=np.float64)

    # Sort row indices stably by (entity, original chronological index)
    order = np.argsort(entities, kind="mergesort")
    sorted_ent = entities[order]
    sorted_ts = ts_all[order]
    sorted_amt = amt_all[order]

    # Identify contiguous entity blocks
    split_pts = np.flatnonzero(sorted_ent[1:] != sorted_ent[:-1]) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [n]))

    for s, e in zip(starts, ends):
        if sorted_ent[s] == "__MISSING__":
            continue
        length = e - s
        if length <= 1:
            continue

        orig_idx = order[s:e]
        t_block = sorted_ts[s:e]
        a_block = sorted_amt[s:e]

        # Prior counts & expanding sums/mean/std (Welford-equivalent via float64 cumulative moments)
        local_idx = np.arange(length, dtype=np.int32)
        prior_cnt[orig_idx] = local_idx

        csum = np.cumsum(a_block, dtype=np.float64)
        csum_sq = np.cumsum(a_block * a_block, dtype=np.float64)
        p_sum = csum - a_block
        p_sum_sq = csum_sq - (a_block * a_block)

        mask = local_idx > 0
        p_mean = np.copy(a_block)
        p_mean[mask] = p_sum[mask] / local_idx[mask]
        prior_mean[orig_idx] = p_mean

        ratio = np.ones(length, dtype=np.float64)
        valid_mean = mask & (p_mean > 1e-6)
        ratio[valid_mean] = np.clip(a_block[valid_mean] / p_mean[valid_mean], 0.0, 50.0)
        amt_ratio[orig_idx] = ratio

        mask2 = local_idx > 1
        p_var = np.zeros(length, dtype=np.float64)
        p_var[mask2] = np.maximum(
            0.0,
            (p_sum_sq[mask2] - (p_sum[mask2] ** 2) / local_idx[mask2]) / (local_idx[mask2] - 1),
        )
        p_std = np.sqrt(p_var)
        z = np.zeros(length, dtype=np.float64)
        valid_std = mask2 & (p_std > 1e-6)
        z[valid_std] = np.clip((a_block[valid_std] - p_mean[valid_std]) / p_std[valid_std], -10.0, 25.0)
        amt_zscore[orig_idx] = z

        # Time since previous transaction
        dt_prev = np.full(length, -1.0, dtype=np.float64)
        dt_prev[1:] = np.maximum(0.0, t_block[1:] - t_block[:-1])
        time_since_last[orig_idx] = dt_prev

        # Sliding window prior counts via searchsorted (O(k log k) per entity block)
        for w in windows_sec:
            left = np.searchsorted(t_block, t_block - w, side="left")
            cnt_arrays[w][orig_idx] = np.maximum(0, local_idx - left)
            if abs(w - 86400.0) < 1e-3:
                # sum of a_block[left[j] : j]
                left_csum = np.where(left > 0, csum[np.maximum(0, left - 1)], 0.0)
                sum_24h[orig_idx] = np.maximum(0.0, p_sum - left_csum)

    for w in windows_sec:
        label = "1h" if abs(w - 3600.0) < 1e-3 else "24h" if abs(w - 86400.0) < 1e-3 else f"{int(w)}s"
        out[f"{prefix}_tx_count_{label}"] = cnt_arrays[w]

    out[f"{prefix}_amt_sum_24h"] = sum_24h
    out[f"{prefix}_prior_tx_count"] = prior_cnt
    out[f"{prefix}_amt_prior_mean"] = prior_mean
    out[f"{prefix}_amt_ratio_to_avg"] = amt_ratio
    out[f"{prefix}_amt_zscore"] = amt_zscore
    out[f"{prefix}_time_since_last_sec"] = time_since_last
    out[f"{prefix}_is_first_seen"] = (prior_cnt == 0).astype(np.int8)

    return pd.DataFrame(out, index=df_sorted.index)


def compute_causal_entity_fanout(
    df_sorted: pd.DataFrame,
    group_col: str,
    target_entity_col: str,
) -> np.ndarray:
    """
    Strictly causal pass: at row i, counts how many DISTINCT `target_entity_col`
    have previously appeared under `group_col` (before row i).
    Ideal for detecting card/account rings sharing the same device, IP, or email domain.
    """
    seen: Dict[str, set] = {}
    groups = df_sorted[group_col].fillna("").astype(str).to_numpy()
    targets = df_sorted[target_entity_col].fillna("").astype(str).to_numpy()
    res = np.zeros(len(df_sorted), dtype=np.int32)
    invalid_vals = {"", "nan", "None", "-1_-1_-1", "none_-1_-1"}

    for i in range(len(df_sorted)):
        g = groups[i]
        t = targets[i]
        if g in invalid_vals or t in invalid_vals:
            continue
        s = seen.get(g)
        if s is None:
            res[i] = 0
            seen[g] = {t}
        else:
            res[i] = len(s)
            s.add(t)

    return res


@dataclass
class TrainOnlyBayesianEncoder:
    """
    Causal Ordered Bayesian Target + Frequency Encoder (CatBoost-style ordered stats).
    - On training rows `0..n_train-1`, row `i` ONLY sees cumulative sums from rows `j < i`
      (never sees its own label `y_i` or any future row `j > i`).
    - On validation/test rows, uses the frozen training-set posterior cleanly.
    """

    cols: List[str]
    smoothing: float = 25.0
    global_prior_: float = 0.0
    mappings_: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)

    def fit_transform_causal_train(
        self, df_train: pd.DataFrame, target_col: str = "is_fraud"
    ) -> pd.DataFrame:
        """Fit posteriors on df_train while computing leak-free ordered features for train."""
        y = df_train[target_col].astype(np.float64).to_numpy()
        self.global_prior_ = float(np.mean(y))
        n_total = len(df_train)
        m = self.smoothing

        # Running global prior up to row i (fallback to overall train prior only for row 0)
        cum_y_all = np.cumsum(y) - y
        cum_n_all = np.arange(n_total, dtype=np.float64)
        running_prior = np.where(cum_n_all > 0, cum_y_all / np.maximum(1.0, cum_n_all), self.global_prior_)

        self.mappings_.clear()
        out = {}

        for col in self.cols:
            if col not in df_train.columns:
                continue
            vals = df_train[col].fillna("__MISSING__").astype(str).to_numpy()

            # Vectorized / single-pass causal expanding encoding inside train
            sum_cat: Dict[str, float] = {}
            cnt_cat: Dict[str, int] = {}
            te_arr = np.empty(n_total, dtype=np.float32)
            freq_arr = np.empty(n_total, dtype=np.float32)

            for i in range(n_total):
                v = vals[i]
                sy = sum_cat.get(v, 0.0)
                cn = cnt_cat.get(v, 0)
                prior_i = running_prior[i]
                te_arr[i] = (sy + m * prior_i) / (cn + m)
                freq_arr[i] = cn / max(1.0, float(i))
                sum_cat[v] = sy + y[i]
                cnt_cat[v] = cn + 1

            out[f"{col}_te_train"] = te_arr
            out[f"{col}_freq_train"] = freq_arr

            # Freeze train-end posterior for unseen val/test evaluation
            col_map: Dict[str, Tuple[float, float]] = {}
            for v, cn in cnt_cat.items():
                sy = sum_cat[v]
                smoothed_rate = (sy + m * self.global_prior_) / (cn + m)
                freq = cn / max(1.0, float(n_total))
                col_map[v] = (smoothed_rate, freq)
            self.mappings_[col] = col_map

        return pd.DataFrame(out, index=df_train.index)

    def fit(self, df_train: pd.DataFrame, target_col: str = "is_fraud") -> "TrainOnlyBayesianEncoder":
        self.fit_transform_causal_train(df_train, target_col=target_col)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, col_map in self.mappings_.items():
            vals = df[col].fillna("__MISSING__").astype(str)
            rates = np.empty(len(df), dtype=np.float32)
            freqs = np.empty(len(df), dtype=np.float32)
            default_pair = (self.global_prior_, 0.0)
            for idx, v in enumerate(vals):
                r, f = col_map.get(v, default_pair)
                rates[idx] = r
                freqs[idx] = f
            out[f"{col}_te_train"] = rates
            out[f"{col}_freq_train"] = freqs
        return pd.DataFrame(out, index=df.index)


def build_ieee_feature_matrix(
    df_sorted: pd.DataFrame,
    encoder: Optional[TrainOnlyBayesianEncoder] = None,
    fit_encoder_slice: Optional[int] = None,
) -> Tuple[pd.DataFrame, TrainOnlyBayesianEncoder]:
    """
    Build clean, leakage-free feature matrix for IEEE-CIS (590,540 real txns).
    Causal aggregations run across the sorted timeline strictly without lookahead;
    target/frequency encoder fits strictly on `df_sorted.iloc[:fit_encoder_slice]`.
    """
    work = df_sorted.copy()

    # Composite card entity fingerprint (closer to real physical cardholder than card1 alone)
    card_entity = (
        work["card1"].fillna(-1).astype(str)
        + "_" + work["card2"].fillna(-1).astype(str)
        + "_" + work["addr1"].fillna(-1).astype(str)
    )
    work["_card_entity"] = card_entity
    work["_device_key"] = (
        work["device_type"].fillna("none").astype(str)
        + "_" + work["id_20"].fillna(-1).astype(str)
        + "_" + work["addr1"].fillna(-1).astype(str)
    )

    # 1. Causal sliding-window velocity & expanding spend stats per card entity
    causal_card = compute_vectorized_causal_entity_stats(
        work, "_card_entity", "transaction_dt", "transaction_amt", prefix="card"
    )

    # 2. Causal email domain velocity
    causal_email = compute_vectorized_causal_entity_stats(
        work, "purchaser_email_domain", "transaction_dt", "transaction_amt", prefix="email"
    )[["email_tx_count_1h", "email_tx_count_24h", "email_amt_ratio_to_avg"]]

    # 3. Causal entity fan-out (card-sharing across device/email rings)
    dev_fanout = compute_causal_entity_fanout(work, "_device_key", "_card_entity")
    email_fanout = compute_causal_entity_fanout(work, "purchaser_email_domain", "_card_entity")

    # 4. Raw non-leaked numeric + encoded categorical columns from IEEE-CIS
    numeric_cols = [
        "transaction_amt", "log_amt", "hour_of_day", "day_of_week", "has_identity",
        "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
        "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
        "D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15",
        "M1_enc", "M2_enc", "M3_enc", "M4_enc", "M5_enc", "M6_enc", "M7_enc", "M8_enc", "M9_enc",
        "id_01", "id_02", "id_03", "id_05", "id_06", "id_09", "id_11", "id_13", "id_17", "id_19", "id_20",
    ]
    available_num = [c for c in numeric_cols if c in work.columns]
    X = work[available_num].copy()

    # Exact amount fractional digits (cents pattern — classic carding/FX fraud signal)
    amt = work["transaction_amt"].fillna(0.0).to_numpy(dtype=np.float64)
    X["amt_decimal"] = np.round(amt - np.floor(amt), 2)
    X["same_email_domain"] = (
        work["purchaser_email_domain"].fillna("none") == work["recipient_email_domain"].fillna("none2")
    ).astype(np.int8)
    X["is_night"] = ((work["hour_of_day"] >= 0) & (work["hour_of_day"] <= 5)).astype(np.int8)
    X["device_distinct_cards"] = dev_fanout
    X["email_distinct_cards"] = email_fanout

    # Combine causal features
    X = pd.concat([X, causal_card, causal_email], axis=1)

    # 5. Causal Ordered Bayesian Target + Frequency Encoding (zero self/future leakage inside train)
    cat_cols = ["product_cd", "card4", "card6", "device_type", "purchaser_email_domain", "recipient_email_domain"]
    if encoder is None:
        if fit_encoder_slice is None:
            raise ValueError("Must specify fit_encoder_slice when encoder is None to prevent target leakage.")
        encoder = TrainOnlyBayesianEncoder(cols=cat_cols, smoothing=25.0)
        te_train = encoder.fit_transform_causal_train(work.iloc[:fit_encoder_slice], target_col="is_fraud")
        te_rest = encoder.transform(work.iloc[fit_encoder_slice:])
        te_df = pd.concat([te_train, te_rest], axis=0)
    else:
        te_df = encoder.transform(work)
    X = pd.concat([X, te_df], axis=1)

    return X.astype(np.float32), encoder


def build_creditcard_feature_matrix(df_sorted: pd.DataFrame) -> pd.DataFrame:
    """
    Build clean feature matrix for CreditCard-284k (Time, V1..V28, Amount).
    Adds purely intra-row + causal global rolling transaction velocity features.
    """
    work = df_sorted.copy()
    v_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in work.columns]
    X = work[v_cols].copy()

    amt = work["transaction_amt"].fillna(0.0).to_numpy(dtype=np.float64)
    ts = work["transaction_dt"].fillna(0.0).to_numpy(dtype=np.float64)
    X["transaction_amt"] = amt
    X["log_amt"] = np.log1p(np.maximum(0.0, amt))
    X["hour_of_day"] = (ts // 3600.0) % 24.0

    # Global causal velocity (past 60s, 1h transaction intensity via searchsorted)
    idx = np.arange(len(ts), dtype=np.int32)
    left_60s = np.searchsorted(ts, ts - 60.0, side="left")
    left_1h = np.searchsorted(ts, ts - 3600.0, side="left")
    X["global_tx_last_60s"] = np.maximum(0, idx - left_60s)
    X["global_tx_last_1h"] = np.maximum(0, idx - left_1h)

    dt_prev = np.full(len(ts), 0.0, dtype=np.float64)
    dt_prev[1:] = np.maximum(0.0, ts[1:] - ts[:-1])
    X["global_dt_prev_sec"] = dt_prev

    # Magnitude of PCA anomaly vector
    v_mat = work[v_cols].to_numpy(dtype=np.float64)
    X["v_l2_norm"] = np.linalg.norm(v_mat, axis=1)

    return X.astype(np.float32)


def build_checkout_feature_matrix(
    df_sorted: pd.DataFrame,
    online_parity_mode: bool = False,
) -> pd.DataFrame:
    """
    Build exact online/offline feature matrix for the semantic Checkout / Return-Fraud schema.
    Uses identical math to CausalFeatureStore so offline training and online FastAPI inference
    have 100% feature parity.
    """
    work = df_sorted.copy()

    if not online_parity_mode:
        causal_cust = compute_vectorized_causal_entity_stats(
            work, "customer_id", "timestamp_sec", "order_amount", prefix="cust"
        )
        dev_fanout = compute_causal_entity_fanout(work, "device_fingerprint", "customer_id")
        ip_fanout = compute_causal_entity_fanout(work, "ip_address", "customer_id")
        tx_count_1h = causal_cust["cust_tx_count_1h"].to_numpy()
        tx_count_24h = causal_cust["cust_tx_count_24h"].to_numpy()
        amt_sum_24h = causal_cust["cust_amt_sum_24h"].to_numpy()
        amt_ratio = causal_cust["cust_amt_ratio_to_avg"].to_numpy()
        amt_zscore = causal_cust["cust_amt_zscore"].to_numpy()
        time_since_last = causal_cust["cust_time_since_last_sec"].to_numpy()
        prior_tx = causal_cust["cust_prior_tx_count"].to_numpy()
        is_first_seen = causal_cust["cust_is_first_seen"].to_numpy()
    else:
        tx_count_1h = work["tx_count_1h"].to_numpy()
        tx_count_24h = work["tx_count_24h"].to_numpy()
        amt_sum_24h = work["amt_sum_24h"].to_numpy()
        amt_ratio = work["amt_ratio_to_user_avg"].to_numpy()
        amt_zscore = work["amt_zscore"].to_numpy()
        time_since_last = work["time_since_last_tx_sec"].to_numpy()
        prior_tx = work["prior_customer_tx_count"].to_numpy()
        is_first_seen = work["is_first_seen_customer"].to_numpy()
        dev_fanout = work["device_distinct_users_all"].to_numpy()
        ip_fanout = work["ip_distinct_users_all"].to_numpy()

    amt = work["order_amount"].fillna(0.0).to_numpy(dtype=np.float64)
    pm = work["payment_method"].fillna("").astype(str).str.upper()
    cat = work["product_category"].fillna("").astype(str).str.lower()
    tier = work["city_tier"].fillna("Tier1").astype(str)
    tod = work["time_of_day"].fillna("afternoon").astype(str).str.lower()

    features = pd.DataFrame({
        "order_amount": amt,
        "log_order_amount": np.log1p(np.maximum(0.0, amt)),
        "is_cod": (pm == "COD").astype(np.float32),
        "is_upi": (pm == "UPI").astype(np.float32),
        "is_card": pm.isin(["CREDIT_CARD", "DEBIT_CARD"]).astype(np.float32),
        "is_high_risk_category": cat.isin(HIGH_RISK_CATEGORIES).astype(np.float32),
        "is_tier3": tier.str.contains("3").astype(np.float32),
        "is_tier2": tier.str.contains("2").astype(np.float32),
        "is_night_order": (tod == "night").astype(np.float32),
        "customer_return_rate": work["customer_return_rate"].fillna(0.0).to_numpy(dtype=np.float32),
        "customer_dispute_count": work["customer_dispute_count"].fillna(0.0).to_numpy(dtype=np.float32),
        "customer_account_age_days": work["customer_account_age_days"].fillna(30.0).to_numpy(dtype=np.float32),
        "discount_percentage": work["discount_percentage"].fillna(0.0).to_numpy(dtype=np.float32),
        "basket_has_multiple_high_value": work["basket_has_multiple_high_value"].astype(np.float32),
        # Strictly causal streaming features
        "tx_count_1h": tx_count_1h.astype(np.float32),
        "tx_count_24h": tx_count_24h.astype(np.float32),
        "amt_sum_24h": amt_sum_24h.astype(np.float32),
        "amt_ratio_to_user_avg": amt_ratio.astype(np.float32),
        "amt_zscore": amt_zscore.astype(np.float32),
        "time_since_last_tx_sec": time_since_last.astype(np.float32),
        "prior_customer_tx_count": prior_tx.astype(np.float32),
        "is_first_seen_customer": is_first_seen.astype(np.float32),
        "device_distinct_users_all": dev_fanout.astype(np.float32),
        "ip_distinct_users_all": ip_fanout.astype(np.float32),
    }, index=work.index)

    # Explicit domain interaction signals
    features["cod_x_high_risk_cat"] = features["is_cod"] * features["is_high_risk_category"]
    features["cod_x_log_amt"] = features["is_cod"] * features["log_order_amount"]
    features["new_acct_x_log_amt"] = (
        (features["customer_account_age_days"] < 21).astype(np.float32) * features["log_order_amount"]
    )
    features["return_rate_x_disputes"] = (
        features["customer_return_rate"] * (1.0 + features["customer_dispute_count"])
    )

    return features.astype(np.float32)
