"""Data loader module using vnstock (source='TCBS') with thread-safe TTL caching."""

from __future__ import annotations

import datetime as dt
import functools
import logging
import math
import re
import threading
import time
from typing import Any, Callable

import pandas as pd

from config import CACHE_TTL, DATA_SOURCE, VALID_PERIODS

logger = logging.getLogger(__name__)

_PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
_TICKER_PATTERN = re.compile(r"^[A-Z0-9]{2,10}$")

# Cache lưu theo khóa (module, qualname, args, sorted_kwargs) -> (expire_ts, value)
_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()


def _make_cache_key(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    """Tạo khóa cache ổn định theo tên hàm và tham số."""
    norm_args = tuple(str(a) if isinstance(a, (list, dict, set)) else a for a in args)
    norm_kwargs = tuple(
        sorted((k, str(v) if isinstance(v, (list, dict, set)) else v) for k, v in kwargs.items())
    )
    return (func.__module__, func.__qualname__, norm_args, norm_kwargs)


def _cached(ttl: int = CACHE_TTL) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator cache in-memory theo tên hàm + args, hỗ trợ copy DataFrame/dict an toàn."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = _make_cache_key(func, args, kwargs)
            now = time.monotonic()
            with _CACHE_LOCK:
                entry = _CACHE.get(key)
                if entry is not None:
                    expire_ts, cached_val = entry
                    if now < expire_ts:
                        if isinstance(cached_val, pd.DataFrame):
                            return cached_val.copy()
                        if isinstance(cached_val, dict):
                            return cached_val.copy()
                        return cached_val
                    _CACHE.pop(key, None)

            result = func(*args, **kwargs)

            # Nếu dữ liệu rỗng / lỗi, cache ngắn để tránh gọi dồn rate-limit nhưng vẫn sớm thử lại
            is_empty = result is None or (isinstance(result, pd.DataFrame) and result.empty)
            effective_ttl = min(ttl, 60) if is_empty else ttl

            with _CACHE_LOCK:
                if isinstance(result, pd.DataFrame):
                    _CACHE[key] = (now + effective_ttl, result.copy())
                elif isinstance(result, dict):
                    _CACHE[key] = (now + effective_ttl, result.copy())
                else:
                    _CACHE[key] = (now + effective_ttl, result)
            return result

        return wrapper

    return decorator


def clear_cache() -> None:
    """Xóa toàn bộ cache trong bộ nhớ."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _normalize_ticker(ticker: str | None) -> str:
    """Chuẩn hóa mã cổ phiếu về chữ in hoa."""
    if not ticker or not isinstance(ticker, str):
        return ""
    return ticker.strip().upper()


def _is_valid_ticker(ticker: str) -> bool:
    """Kiểm tra định dạng cơ bản của mã cổ phiếu Việt Nam."""
    return bool(_TICKER_PATTERN.match(ticker))


def _empty_price_df() -> pd.DataFrame:
    """Trả về DataFrame giá rỗng đúng hợp đồng cột."""
    return pd.DataFrame(
        {
            "Date": pd.Series(dtype="datetime64[ns]"),
            "Open": pd.Series(dtype="float64"),
            "High": pd.Series(dtype="float64"),
            "Low": pd.Series(dtype="float64"),
            "Close": pd.Series(dtype="float64"),
            "Volume": pd.Series(dtype="float64"),
        }
    )


def _empty_financial_summary(ticker: str) -> dict[str, Any]:
    """Trả về dict tóm tắt tài chính với đầy đủ khóa cứng và giá trị None."""
    return {
        "ticker": ticker,
        "industry": None,
        "pe": None,
        "pb": None,
        "roe": None,
        "roa": None,
        "eps": None,
        "bvps": None,
        "revenue": None,
        "net_profit": None,
        "net_margin": None,
        "total_debt": None,
        "equity": None,
        "debt_to_equity": None,
        "dividend_yield": None,
    }


def _safe_float(value: Any) -> float | None:
    """Chuyển đổi giá trị sang float an toàn; trả None nếu thiếu/NaN/inf."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("%", "")
        if cleaned in ("", "-", "—", "N/A", "n/a", "None", "null", "nan", "NaN"):
            return None
        try:
            fval = float(cleaned)
            return None if (math.isnan(fval) or math.isinf(fval)) else fval
        except ValueError:
            return None
    try:
        if pd.isna(value):
            return None
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    except (TypeError, ValueError):
        return None


def _norm_key(name: Any) -> str:
    """Chuẩn hóa tên cột/nhãn để so khớp không phân biệt hoa thường và khoảng trắng."""
    if isinstance(name, tuple):
        joined = "_".join(str(part).strip() for part in name if str(part).strip() != "")
    else:
        joined = str(name)
    text = joined.strip().lower()
    text = re.sub(r"[\s\-/()]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Làm phẳng MultiIndex columns nếu có và chuẩn hóa về str."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(p).strip() for p in col if str(p).strip() and str(p).strip().lower() != "nan")
            for col in out.columns.values
        ]
    else:
        out.columns = [str(c).strip() for c in out.columns]
    return out


def _get_vnstock_stock(symbol: str) -> Any | None:
    """Khởi tạo đối tượng vnstock stock với nguồn TCBS, bọc lỗi an toàn."""
    try:
        from vnstock import Vnstock

        return Vnstock().stock(symbol=symbol, source=DATA_SOURCE)
    except Exception as exc:
        logger.warning("Không thể khởi tạo vnstock cho mã %s: %s", symbol, exc)
        return None


def _period_to_dates(period: str) -> tuple[str, str]:
    """Chuyển mã khoảng thời gian sang chuỗi ngày (start, end) định dạng YYYY-MM-DD."""
    today = dt.date.today()
    p = (period or "1Y").strip().upper()
    if p not in VALID_PERIODS:
        p = "1Y"

    days_map = {
        "1W": 10,     # dư vài ngày cuối tuần/lễ để đảm bảo đủ phiên
        "1M": 32,
        "3M": 95,
        "6M": 185,
        "1Y": 370,
        "2Y": 740,
        "5Y": 1835,
    }
    if p == "MAX":
        start_date = dt.date(2000, 1, 1)
    else:
        start_date = today - dt.timedelta(days=days_map.get(p, 370))
    return start_date.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")


@_cached(ttl=CACHE_TTL)
def get_stock_history(ticker: str, period: str = "1Y") -> pd.DataFrame:
    """Lấy lịch sử giá cổ phiếu từ TCBS và chuẩn hóa cột theo hợp đồng."""
    symbol = _normalize_ticker(ticker)
    if not _is_valid_ticker(symbol):
        return _empty_price_df()

    period_key = (period or "1Y").strip().upper()
    if period_key not in VALID_PERIODS:
        period_key = "1Y"

    stock = _get_vnstock_stock(symbol)
    if stock is None:
        return _empty_price_df()

    start_str, end_str = _period_to_dates(period_key)

    try:
        raw_df = stock.quote.history(start=start_str, end=end_str, interval="1D")
    except Exception as exc:
        logger.warning("Lỗi lấy lịch sử giá %s (%s): %s", symbol, period_key, exc)
        return _empty_price_df()

    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return _empty_price_df()

    try:
        df = _flatten_columns(raw_df)

        # Map tên cột tiếng Việt / tiếng Anh / biến thể -> tên chuẩn
        col_map = {
            "time": "Date",
            "date": "Date",
            "ngay": "Date",
            "ngày": "Date",
            "ngay_giao_dich": "Date",
            "ngày_giao_dịch": "Date",
            "tradingdate": "Date",
            "trading_date": "Date",
            "open": "Open",
            "mo_cua": "Open",
            "mở_cửa": "Open",
            "gia_mo_cua": "Open",
            "giá_mở_cửa": "Open",
            "high": "High",
            "cao": "High",
            "cao_nhat": "High",
            "cao_nhất": "High",
            "gia_cao_nhat": "High",
            "giá_cao_nhất": "High",
            "low": "Low",
            "thap": "Low",
            "thấp": "Low",
            "thap_nhat": "Low",
            "thấp_nhất": "Low",
            "gia_thap_nhat": "Low",
            "giá_thấp_nhất": "Low",
            "close": "Close",
            "dong_cua": "Close",
            "đóng_cửa": "Close",
            "gia_dong_cua": "Close",
            "giá_đóng_cửa": "Close",
            "volume": "Volume",
            "vol": "Volume",
            "khoi_luong": "Volume",
            "khối_lượng": "Volume",
            "klgd": "Volume",
        }

        rename_dict: dict[str, str] = {}
        used_targets: set[str] = set()
        for col in df.columns:
            target = col_map.get(_norm_key(col))
            if target and target not in used_targets:
                rename_dict[col] = target
                used_targets.add(target)

        df = df.rename(columns=rename_dict)

        if "Date" not in df.columns or "Close" not in df.columns:
            return _empty_price_df()

        # Đảm bảo đủ cột theo hợp đồng
        for col in _PRICE_COLUMNS:
            if col not in df.columns:
                df[col] = float("nan") if col != "Date" else pd.NaT

        df = df[_PRICE_COLUMNS].copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        for num_col in ("Open", "High", "Low", "Close", "Volume"):
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").astype("float64")

        df = df.dropna(subset=["Date", "Close"])
        if df.empty:
            return _empty_price_df()

        # Bỏ timezone nếu có để Plotly và phép so sánh ngày ổn định
        if getattr(df["Date"].dt, "tz", None) is not None:
            df["Date"] = df["Date"].dt.tz_convert(None)

        df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

        # Cắt lại đúng số phiên/ngày gần nhất cho 1W (vì start_str lấy dư ngày nghỉ)
        if period_key == "1W" and len(df) > 7:
            cutoff = df["Date"].max() - pd.Timedelta(days=7)
            df = df[df["Date"] >= cutoff].reset_index(drop=True)

        # TCBS lịch sử giá thường trả đơn vị nghìn đồng (vd: 65.2 thay vì 65200)
        # Quy đổi về VND để khớp EPS/BVPS/Fair Value
        median_close = _safe_float(df["Close"].median())
        if median_close is not None and 0 < median_close < 1000:
            for price_col in ("Open", "High", "Low", "Close"):
                df[price_col] = df[price_col] * 1000.0

        return df
    except Exception as exc:
        logger.warning("Lỗi chuẩn hóa dữ liệu giá %s: %s", symbol, exc)
        return _empty_price_df()


def _extract_from_wide_df(
    df: pd.DataFrame,
    alias_map: dict[str, list[str]],
) -> tuple[dict[str, float | None], pd.DataFrame | None]:
    """Trích xuất giá trị từ DataFrame bảng ngang (mỗi dòng = 1 kỳ báo cáo)."""
    out: dict[str, float | None] = {k: None for k in alias_map}
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return out, None

    norm_df = _flatten_columns(df)
    norm_col_lookup: dict[str, str] = {}
    for col in norm_df.columns:
        nk = _norm_key(col)
        if nk not in norm_col_lookup:
            norm_col_lookup[nk] = col

    # Sắp xếp lấy kỳ mới nhất (thường là dòng đầu trên TCBS hoặc theo cột year/year_report)
    sort_cols = [
        norm_col_lookup[k]
        for k in ("year_report", "year", "năm", "quarter", "quý", "period", "kỳ")
        if k in norm_col_lookup
    ]
    if sort_cols:
        try:
            temp = norm_df.copy()
            for sc in sort_cols:
                temp[sc] = pd.to_numeric(temp[sc], errors="coerce")
            norm_df = temp.sort_values(by=sort_cols, ascending=False, na_position="last")
        except Exception:
            pass

    for target_key, aliases in alias_map.items():
        matched_col = None
        for alias in aliases:
            na = _norm_key(alias)
            if na in norm_col_lookup:
                matched_col = norm_col_lookup[na]
                break
        if matched_col is None:
            # Tìm khớp chứa chuỗi con (chỉ khi không trùng với từ khóa gây nhầm)
            for alias in aliases:
                na = _norm_key(alias)
                if len(na) >= 5:
                    for nk, orig_col in norm_col_lookup.items():
                        if na in nk:
                            matched_col = orig_col
                            break
                if matched_col is not None:
                    break
        if matched_col is None:
            continue

        # Lấy giá trị hợp lệ đầu tiên (kỳ mới nhất có dữ liệu)
        for val in norm_df[matched_col].tolist():
            fval = _safe_float(val)
            if fval is not None:
                out[target_key] = fval
                break

    return out, norm_df


def _is_tidy_format(df: pd.DataFrame) -> bool:
    """Nhận diện DataFrame báo cáo tài chính dạng dọc (tidy/long) ở vnstock mới."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return False
    cols = {_norm_key(c) for c in df.columns}
    has_val = "value" in cols or "giá_trị" in cols or "gia_tri" in cols
    has_id_or_name = bool(cols & {"id", "item_code", "name", "chỉ_tiêu", "chi_tieu", "item"})
    return has_val and has_id_or_name


def _extract_from_tidy_df(
    df: pd.DataFrame,
    id_keywords: dict[str, list[str]],
) -> tuple[dict[str, float | None], str | None]:
    """Trích xuất chỉ số từ DataFrame dạng dọc (id, name, unit, year/period, value)."""
    out: dict[str, float | None] = {k: None for k in id_keywords}
    detected_unit: str | None = None
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return out, None

    norm_df = _flatten_columns(df).copy()
    lookup = {_norm_key(c): c for c in norm_df.columns}

    id_col = next((lookup[k] for k in ("id", "item_code", "code") if k in lookup), None)
    name_col = next((lookup[k] for k in ("name", "item", "chỉ_tiêu", "chi_tieu") if k in lookup), None)
    val_col = next((lookup[k] for k in ("value", "giá_trị", "gia_tri") if k in lookup), None)
    unit_col = next((lookup[k] for k in ("unit", "đơn_vị", "don_vi") if k in lookup), None)
    year_col = next((lookup[k] for k in ("year", "year_report", "năm", "period", "time") if k in lookup), None)

    if val_col is None:
        return out, None

    if year_col is not None:
        try:
            norm_df["_sort_period"] = pd.to_numeric(norm_df[year_col], errors="coerce")
            norm_df = norm_df.sort_values("_sort_period", ascending=False, na_position="last")
        except Exception:
            pass

    for target_key, patterns in id_keywords.items():
        pat_norms = [_norm_key(p) for p in patterns]
        for _, row in norm_df.iterrows():
            id_text = _norm_key(row[id_col]) if id_col else ""
            name_text = _norm_key(row[name_col]) if name_col else ""
            matched = any(
                (p == id_text or (len(p) >= 5 and p in id_text))
                or (p == name_text or (len(p) >= 5 and p in name_text))
                for p in pat_norms
            )
            if matched:
                fval = _safe_float(row[val_col])
                if fval is not None:
                    out[target_key] = fval
                    if unit_col and detected_unit is None:
                        u = row[unit_col]
                        if isinstance(u, str) and u.strip():
                            detected_unit = u.strip().lower()
                    break

    return out, detected_unit


def _normalize_percent_scale(
    val: float | None,
    df: pd.DataFrame | None,
    col_aliases: list[str],
    threshold: float = 1.5,
) -> float | None:
    """Quy đổi chỉ số dạng thập phân (0.25) sang phần trăm (25.0) một cách nhất quán."""
    if val is None:
        return None
    if df is not None and not df.empty:
        norm_lookup = {_norm_key(c): c for c in df.columns}
        for alias in col_aliases:
            col = norm_lookup.get(_norm_key(alias))
            if col is not None:
                series = pd.to_numeric(df[col], errors="coerce").dropna().abs()
                if not series.empty:
                    # Nếu toàn bộ chuỗi lịch sử đều <= ngưỡng (ví dụ TCBS trả 0.01..0.45), là tỷ lệ thập phân
                    return val * 100.0 if float(series.max()) <= threshold else val
    return val * 100.0 if abs(val) <= threshold else val


def _extract_industry(stock: Any) -> str | None:
    """Lấy thông tin ngành từ company.overview(), trả None nếu lỗi."""
    try:
        ov = stock.company.overview()
    except Exception as exc:
        logger.debug("Không lấy được overview ngành: %s", exc)
        return None

    if ov is None or not isinstance(ov, pd.DataFrame) or ov.empty:
        return None

    try:
        ov = _flatten_columns(ov)
        lookup = {_norm_key(c): c for c in ov.columns}
        candidates = (
            "industry",
            "ngành",
            "nganh",
            "icb_name3",
            "icb_name2",
            "icb_name4",
            "sector",
            "industry_en",
        )
        for key in candidates:
            col = lookup.get(key)
            if col is not None:
                val = ov.iloc[0][col]
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    text = str(val).strip()
                    if text and text.lower() not in ("nan", "none", "n/a"):
                        return text
    except Exception as exc:
        logger.debug("Lỗi parse ngành từ overview: %s", exc)
    return None


def _safe_call_finance(func: Callable[..., Any], **kwargs: Any) -> pd.DataFrame | None:
    """Gọi hàm tài chính vnstock linh hoạt theo tham số hỗ trợ ở từng phiên bản."""
    try:
        res = func(**kwargs)
        return res if isinstance(res, pd.DataFrame) and not res.empty else None
    except TypeError:
        # Một số phiên bản vnstock cũ/mới không nhận 'lang' hoặc 'dropna'
        simplified = {k: v for k, v in kwargs.items() if k == "period"}
        try:
            res = func(**simplified)
            return res if isinstance(res, pd.DataFrame) and not res.empty else None
        except Exception as exc:
            logger.debug("Lỗi gọi hàm tài chính (%s): %s", func, exc)
            return None
    except Exception as exc:
        logger.debug("Lỗi gọi hàm tài chính (%s): %s", func, exc)
        return None


@_cached(ttl=CACHE_TTL)
def get_financial_summary(ticker: str) -> dict[str, Any]:
    """Lấy tóm tắt các chỉ số tài chính theo hợp đồng khóa cứng từ TCBS."""
    symbol = _normalize_ticker(ticker)
    summary = _empty_financial_summary(symbol)

    if not _is_valid_ticker(symbol):
        return summary

    stock = _get_vnstock_stock(symbol)
    if stock is None:
        return summary

    # 1. Ngành
    summary["industry"] = _extract_industry(stock)

    # 2. Chỉ số tài chính (ratio)
    ratio_aliases = {
        "pe": ["price_to_earning", "pe", "p_e", "p/e"],
        "pb": ["price_to_book", "pb", "p_b", "p/b"],
        "roe": ["roe", "return_on_equity"],
        "roa": ["roa", "return_on_assets"],
        "eps": ["earning_per_share", "eps"],
        "bvps": ["book_value_per_share", "bvps"],
        "net_margin": [
            "post_tax_margin",
            "net_profit_margin",
            "net_margin",
            "biên_lợi_nhuận_ròng",
            "bien_loi_nhuan_rong",
            "tỷ_suất_lợi_nhuận_sau_thuế",
        ],
        "debt_to_equity": [
            "debt_on_equity",
            "debt_to_equity",
            "d_e",
            "nợ_trên_vốn_chủ_sở_hữu",
            "no_tren_von_chu_so_huu",
        ],
        "dividend_yield": [
            "dividend",
            "dividend_yield",
            "ty_suat_co_tuc",
            "tỷ_suất_cổ_tức",
            "cổ_tức",
        ],
    }

    ratio_df = _safe_call_finance(stock.finance.ratio, period="year", lang="en", dropna=True)
    if ratio_df is not None:
        try:
            if _is_tidy_format(ratio_df):
                extracted, _ = _extract_from_tidy_df(ratio_df, ratio_aliases)
                norm_ratio_df = None
            else:
                extracted, norm_ratio_df = _extract_from_wide_df(ratio_df, ratio_aliases)

            summary["pe"] = extracted.get("pe")
            summary["pb"] = extracted.get("pb")
            summary["eps"] = extracted.get("eps")
            summary["bvps"] = extracted.get("bvps")
            summary["debt_to_equity"] = extracted.get("debt_to_equity")

            summary["roe"] = _normalize_percent_scale(
                extracted.get("roe"), norm_ratio_df, ratio_aliases["roe"], threshold=1.5
            )
            summary["roa"] = _normalize_percent_scale(
                extracted.get("roa"), norm_ratio_df, ratio_aliases["roa"], threshold=1.0
            )
            summary["net_margin"] = _normalize_percent_scale(
                extracted.get("net_margin"), norm_ratio_df, ratio_aliases["net_margin"], threshold=1.5
            )
            summary["dividend_yield"] = _normalize_percent_scale(
                extracted.get("dividend_yield"), norm_ratio_df, ratio_aliases["dividend_yield"], threshold=0.5
            )
        except Exception as exc:
            logger.warning("Lỗi đọc bảng ratio %s: %s", symbol, exc)

    # 3. Kết quả kinh doanh (income_statement)
    income_aliases = {
        "revenue": [
            "revenue",
            "is_net_revenue",
            "net_revenue",
            "doanh_thu_thuần",
            "doanh_thu_thuan",
            "doanh_thu",
            "tổng_thu_nhập_hoạt_động",
        ],
        "net_profit": [
            "post_tax_profit",
            "is_net_profit_after_tax",
            "net_profit",
            "net_profit_after_tax",
            "attribute_to_parent_company",
            "lợi_nhuận_sau_thuế",
            "loi_nhuan_sau_thue",
            "lợi_nhuận_ròng",
            "lợi_nhuận_sau_thuế_của_cổ_đông_công_ty_mẹ",
        ],
    }
    income_unit: str | None = None
    income_df = _safe_call_finance(stock.finance.income_statement, period="year", lang="en", dropna=True)
    if income_df is not None:
        try:
            if _is_tidy_format(income_df):
                extracted, income_unit = _extract_from_tidy_df(income_df, income_aliases)
            else:
                extracted, _ = _extract_from_wide_df(income_df, income_aliases)
            summary["revenue"] = extracted.get("revenue")
            summary["net_profit"] = extracted.get("net_profit")
        except Exception as exc:
            logger.warning("Lỗi đọc báo cáo KQKD %s: %s", symbol, exc)

    # 4. Bảng cân đối kế toán (balance_sheet)
    balance_aliases = {
        "total_debt": [
            "total_debt",
            "debt",
            "bs_total_debt",
            "tổng_nợ_vay",
            "tong_no_vay",
            "nợ_phải_trả",
            "no_phai_tra",
        ],
        "short_debt": [
            "short_debt",
            "short_term_debt",
            "short_term_borrowings",
            "vay_và_nợ_thuê_tài_chính_ngắn_hạn",
            "nợ_ngắn_hạn",
        ],
        "long_debt": [
            "long_debt",
            "long_term_debt",
            "long_term_borrowings",
            "vay_và_nợ_thuê_tài_chính_dài_hạn",
            "nợ_dài_hạn",
        ],
        "equity": [
            "equity",
            "bs_equity",
            "owners_equity",
            "total_equity",
            "vốn_chủ_sở_hữu",
            "von_chu_so_huu",
        ],
    }
    balance_unit: str | None = None
    balance_df = _safe_call_finance(stock.finance.balance_sheet, period="year", lang="en", dropna=True)
    if balance_df is not None:
        try:
            if _is_tidy_format(balance_df):
                extracted, balance_unit = _extract_from_tidy_df(balance_df, balance_aliases)
            else:
                extracted, _ = _extract_from_wide_df(balance_df, balance_aliases)

            total_debt = extracted.get("total_debt")
            if total_debt is None:
                s_debt = extracted.get("short_debt")
                l_debt = extracted.get("long_debt")
                if s_debt is not None or l_debt is not None:
                    total_debt = (s_debt or 0.0) + (l_debt or 0.0)

            summary["total_debt"] = total_debt
            summary["equity"] = extracted.get("equity")
        except Exception as exc:
            logger.warning("Lỗi đọc bảng CĐKT %s: %s", symbol, exc)

    # 5. Quy đổi thống nhất đơn vị tiền tệ quy mô lớn (doanh thu, LNST, nợ, VCSH) về VND
    # TCBS thường trả đơn vị tỷ VND; dùng cùng một hệ số scale cho mọi chỉ tiêu để bảo toàn tỷ số
    unit_hint = " ".join(u for u in (income_unit, balance_unit) if u)
    money_keys = ("revenue", "net_profit", "total_debt", "equity")
    scale = 1.0
    if "tỷ" in unit_hint or "billion" in unit_hint:
        scale = 1e9
    elif "triệu" in unit_hint or "million" in unit_hint:
        scale = 1e6
    else:
        magnitudes = [abs(summary[k]) for k in money_keys if summary[k] is not None and summary[k] != 0]
        if magnitudes and max(magnitudes) < 1e8:
            scale = 1e9

    if scale != 1.0:
        for k in money_keys:
            if summary[k] is not None:
                summary[k] = summary[k] * scale

    # 6. Tính bù chỉ số còn thiếu (chặn chia cho 0, giữ None nếu thiếu dữ liệu)
    if (
        summary["net_margin"] is None
        and summary["net_profit"] is not None
        and summary["revenue"] is not None
        and summary["revenue"] > 0
    ):
        summary["net_margin"] = (summary["net_profit"] / summary["revenue"]) * 100.0

    if (
        summary["debt_to_equity"] is None
        and summary["total_debt"] is not None
        and summary["equity"] is not None
        and summary["equity"] > 0
    ):
        summary["debt_to_equity"] = summary["total_debt"] / summary["equity"]

    return summary
