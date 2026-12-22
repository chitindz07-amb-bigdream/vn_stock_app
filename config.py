import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Tải .env nếu có python-dotenv (local); trên Streamlit Cloud không bắt buộc phải cài gói này
try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=BASE_DIR / ".env")
except ImportError:
    pass


def get_gemini_api_key() -> str:
    """Đọc GEMINI_API_KEY từ biến môi trường (.env) hoặc Streamlit Secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    # Fallback cho Streamlit Community Cloud (Settings -> Secrets)
    try:
        import streamlit as st

        secret_val = st.secrets.get("GEMINI_API_KEY", "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


PAGE_CONFIG = {
    "page_title": "Phân tích cổ phiếu Việt Nam",
    "page_icon": "📈",
    "layout": "wide",
    "initial_sidebar_state": "collapsed",
}

DEFAULT_TICKERS = ["VNM", "HPG", "FPT", "VIC", "VHM", "MSN", "MWG", "TCB"]

GEMINI_API_KEY = get_gemini_api_key()
GEMINI_MODEL = "gemini-2.5-flash"

CACHE_TTL = 3600  # giây (1 giờ)

VALID_PERIODS = ["1W", "1M", "3M", "6M", "1Y", "2Y", "5Y", "MAX"]
DATA_SOURCE = "DNSE"
FALLBACK_SOURCES = ["DNSE", "VNDirect", "TCBS"]
