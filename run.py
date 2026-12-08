"""
RiskCheck — Entry Point
Start both the API server and dashboard.
"""
import subprocess
import sys
import os
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def start_api():
    """Start the FastAPI backend."""
    print("🚀 Starting RiskCheck API server...")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "app.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload"
    ], cwd=PROJECT_ROOT)


def start_dashboard():
    """Start the Streamlit dashboard."""
    print("📊 Starting RiskCheck Dashboard...")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "dashboard/app.py",
        "--server.port", "8501",
        "--server.headless", "true",
    ], cwd=PROJECT_ROOT)


def generate_data():
    """Generate synthetic data."""
    print("📦 Generating synthetic data...")
    from app.models.database import init_db
    init_db()
    from app.data.generator import generate_to_csv
    generate_to_csv()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "api":
            start_api()
        elif cmd == "dashboard":
            start_dashboard()
        elif cmd == "generate":
            generate_data()
        elif cmd == "evaluate":
            import asyncio
            from evaluation.evaluate import run_evaluation
            threshold = int(sys.argv[2]) if len(sys.argv) > 2 else 50
            asyncio.run(run_evaluation(threshold))
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python run.py [api|dashboard|generate|evaluate]")
    else:
        print("""
🛡️  RiskCheck — Merchant Fraud Screening & Chargeback Defense

Commands:
  python run.py generate    Generate synthetic data (10,000 transactions)
  python run.py api         Start FastAPI backend (port 8000)
  python run.py dashboard   Start Streamlit dashboard (port 8501)
  python run.py evaluate    Run evaluation on test set

Quick Start:
  1. python run.py generate
  2. python run.py api       (in terminal 1)
  3. python run.py dashboard  (in terminal 2)
  4. Open http://localhost:8501
        """)
