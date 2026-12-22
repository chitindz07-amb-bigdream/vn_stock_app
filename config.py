import os
from pathlib import Path

from dotenv import load_dotenv

# Luôn nạp .env nằm cạnh config.py bất kể thư mục chạy streamlit
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

PAGE_CONFIG = {
    "page_title": "Phân tích cổ phiếu Việt Nam",
    "page_icon": "📈",
    "layout": "wide",
    "initial_sidebar_state": "collapsed",
}

DEFAULT_TICKERS = ["VNM", "HPG", "FPT", "VIC", "VHM", "MSN", "MWG", "TCB"]

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
CLAUDE_MODEL = "claude-sonnet-4-20250514"

CACHE_TTL = 3600  # giây (1 giờ)

VALID_PERIODS = ["1W", "1M", "3M", "6M", "1Y", "2Y", "5Y", "MAX"]
DATA_SOURCE = "TCBS"
