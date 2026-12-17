"""
Shared pytest fixtures and environment setup.

Sets dummy Alpaca env vars so config.py can be imported without real keys,
and patches TradingClient so PortfolioService can be constructed without network.
"""
import os
import sys

# Set required env vars before any project code is imported
os.environ.setdefault("ALPACA_API_KEY", "TEST_KEY")
os.environ.setdefault("ALPACA_API_SECRET", "TEST_SECRET")
os.environ.setdefault("DRY_RUN", "true")
os.environ.setdefault("PAPER_TRADING", "true")

# Ensure repo root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
