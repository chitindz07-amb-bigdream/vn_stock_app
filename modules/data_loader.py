"""Data loader module using vnstock (primary='VCI', fallback='TCBS'/'MSN') with TTL caching and error capture."""

from __future__ import annotations

import datetime as dt
import functools
import logging
import math
import re
import threading
import time
import traceback
from typing import Any, Callable

import pandas as pd

from config import CACHE_TTL, DATA_SOURCE, FALLBACK_SOURCES, VALID_PERIODS

logger = logging.getLogger(__name__)

_PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
_TICKER_PATTERN = re.compile(r"^[A-Z0-9]{2,10}$")

# Cache lưu theo khóa (module, qualname, args, sorted_kwargs) -> (expire_ts, value)
_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()

# Lưu chi tiết lỗi kỹ thuật gần nhất theo từng mã (để UI hiển thị debug rõ ràng)
_LAST_ERRORS: dict[str, dict[str, list[str]]] = {}
_ERRORS_LOCK = threading.Lock()


def _record_errors(ticker: str, bucket: str, errors_list: list[str]) -> None:
    """Lưu danh sách lỗi gần nhất cho một mã & nhóm dữ liệu (price/finance)."""
    sym = _normalize_ticker(ticker)
    with _ERRORS_LOCK:
        entry = _LAST_ERRORS.setdefault(sym, {})
        entry[bucket] = list(errors_list)


def get_last_errors(ticker: str | None = None) -> list[str]:
    """Trả về danh sách thông báo lỗi kỹ thuật gần nhất cho UI debug."""
    with _ERRORS_LOCK:
        if ticker is None:
            merged: list[str] = []
            for buckets in _LAST_ERRORS.values():
                for errs in buckets.values():
                    merged.extend(errs)
            return merged
        sym = _normalize_ticker(ticker)
        buckets = _LAST_ERRORS.get(sym, {})
        merged = []
        for errs in buckets.values():
            merged.extend(errs)
        return merged


def get_vnstock_version() -> str:
    """Trả về phiên bản thư viện vnstock đang cài trên môi trường."""
    try:
        import importlib.metadata as meta

        return meta.version("vnstock")
    except Exception:
        try:
            import vnstock

            return str(getattr(vnstock, "__version__", "unknown"))
        except Exception as exc:
            return f"không import được vnstock ({type(exc).__name__}: {exc})"


def _get_sources() -> list[str]:
    """Trả về danh sách nguồn dữ liệu theo thứ tự ưu tiên, không trùng lặp."""
    ordered: list[str] = []
    for src in [DATA_SOURCE, *FALLBACK_SOURCES]:
        s = (src or "").strip().upper()
        if s and s not in ordered:
            ordered.append(s)
    return ordered or ["VCI", "TCBS", "MSN"]


def _format_exc(prefix: str, exc: Exception) -> str:
    """Định dạng ngắn gọn exception + dòng cuối traceback để người dùng dễ debug."""
    tb_lines = traceback.format_exception_only(type(exc), exc)
    short = "".join(tb_lines).strip()
    return f"[{prefix}] {short}"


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
            if isinstance(result, dict):
                numeric_vals = [
                    v
                    for k, v in result.items()
                    if k not in ("ticker", "industry") and v is not None
                ]
                is_empty = len(numeric_vals) == 0
            effective_ttl = min(ttl, 30) if is_empty else ttl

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
    """Xóa toàn bộ cache trong bộ nhớ và lỗi cũ."""
    with _CACHE_LOCK:
        _CACHE.clear()
    with _ERRORS_LOCK:
        _LAST_ERRORS.clear()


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
    if value is None or isinstance(value, bool):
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
    text = re.sub(r"[\s\-/()%]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Làm phẳng MultiIndex columns (đặc biệt ở nguồn VCI) và chuẩn hóa về str."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(p).strip() for p in col if str(p).strip() and str(p).strip().lower() != "nan")
            for col in out.columns.values
        ]
    else:
        out.columns = [str(c).strip() for c in out.columns]
    return out


def _get_vnstock_stock(symbol: str, source: str, errors_out: list[str] | None = None) -> Any | None:
    """Khởi tạo đối tượng vnstock stock theo nguồn chỉ định, ghi nhận lỗi gốc."""
    try:
        from vnstock import Vnstock

        return Vnstock().stock(symbol=symbol, source=source)
    except Exception as exc:
        msg = _format_exc(f"init:{source}", exc)
        logger.warning("%s (%s)", msg, symbol)
        if errors_out is not None:
            errors_out.append(msg)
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


def _normalize_price_df(raw_df: pd.DataFrame, period_key: str) -> pd.DataFrame:
    """Chuẩn hóa DataFrame lịch sử giá về các cột Date, Open, High, Low, Close, Volume."""
    df = _flatten_columns(raw_df)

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

    if getattr(df["Date"].dt, "tz", None) is not None:
        df["Date"] = df["Date"].dt.tz_convert(None)

    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    if period_key == "1W" and len(df) > 7:
        cutoff = df["Date"].max() - pd.Timedelta(days=7)
        df = df[df["Date"] >= cutoff].reset_index(drop=True)

    # VCI/TCBS lịch sử giá thường trả đơn vị nghìn đồng (vd: 27.5 thay vì 27500)
    median_close = _safe_float(df["Close"].median())
    if median_close is not None and 0 < median_close < 1000:
        for price_col in ("Open", "High", "Low", "Close"):
            df[price_col] = df[price_col] * 1000.0

    return df


@_cached(ttl=CACHE_TTL)
def get_stock_history(ticker: str, period: str = "1Y") -> pd.DataFrame:
    """Lấy lịch sử giá cổ phiếu, ưu tiên VCI và tự động dự phòng sang TCBS / MSN."""
    symbol = _normalize_ticker(ticker)
    errors: list[str] = []
    if not _is_valid_ticker(symbol):
        _record_errors(symbol, "price", [f"[price] Mã không hợp lệ: {ticker!r}"])
        return _empty_price_df()

    period_key = (period or "1Y").strip().upper()
    if period_key not in VALID_PERIODS:
        period_key = "1Y"

    start_str, end_str = _period_to_dates(period_key)

    for src in _get_sources():
        stock = _get_vnstock_stock(symbol, source=src, errors_out=errors)
        if stock is None:
            continue

        try:
            raw_df = stock.quote.history(start=start_str, end=end_str, interval="1D")
        except Exception as exc:
            errors.append(_format_exc(f"price:{src}.quote.history", exc))
            logger.warning("Lỗi lấy lịch sử giá %s từ %s (%s): %s", symbol, src, period_key, exc)
            continue

        if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            errors.append(f"[price:{src}.quote.history] Trả về DataFrame rỗng")
            continue

        try:
            norm_df = _normalize_price_df(raw_df, period_key)
            if not norm_df.empty:
                _record_errors(symbol, "price", [])
                return norm_df
            errors.append(
                f"[price:{src}.normalize] Không khớp cột Date/Close (cột gốc: {list(raw_df.columns)[:8]})"
            )
        except Exception as exc:
            errors.append(_format_exc(f"price:{src}.normalize", exc))
            logger.warning("Lỗi chuẩn hóa dữ liệu giá %s (%s): %s", symbol, src, exc)

    _record_errors(symbol, "price", errors)
    return _empty_price_df()


def _extract_from_wide_df(
    df: pd.DataFrame,
    alias_map: dict[str, list[str]],
) -> tuple[dict[str, float | None], pd.DataFrame | None]:
    """Trích xuất giá trị từ DataFrame bảng ngang (hỗ trợ cả cột MultiIndex đã flatten của VCI)."""
    out: dict[str, float | None] = {k: None for k in alias_map}
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return out, None

    norm_df = _flatten_columns(df)
    norm_col_lookup: dict[str, str] = {}
    for col in norm_df.columns:
        nk = _norm_key(col)
        if nk not in norm_col_lookup:
            norm_col_lookup[nk] = col

    # Sắp xếp lấy kỳ mới nhất (năm/quý giảm dần)
    sort_cols: list[str] = []
    for k in ("year_report", "year", "năm", "meta_yearreport", "meta_year", "quarter", "quý", "period", "kỳ"):
        if k in norm_col_lookup and norm_col_lookup[k] not in sort_cols:
            sort_cols.append(norm_col_lookup[k])
    if not sort_cols:
        for nk, orig_col in norm_col_lookup.items():
            if nk.endswith("_yearreport") or nk.endswith("_year") or nk == "nam":
                sort_cols.append(orig_col)
                break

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
        # 1) Khớp chính xác
        for alias in aliases:
            na = _norm_key(alias)
            if na in norm_col_lookup:
                matched_col = norm_col_lookup[na]
                break
        # 2) Khớp phần đuôi sau dấu '_' (rất hữu ích cho VCI MultiIndex đã flatten: vd "chi_tieu_dinh_gia_p_e")
        if matched_col is None:
            for alias in aliases:
                na = _norm_key(alias)
                if len(na) >= 3:
                    for nk, orig_col in norm_col_lookup.items():
                        if nk == na or nk.endswith(f"_{na}"):
                            matched_col = orig_col
                            break
                if matched_col is not None:
                    break
        # 3) Khớp chứa chuỗi con (chỉ áp dụng cho từ khóa đủ dài để tránh khớp nhầm)
        if matched_col is None:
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
        matched_col = None
        for alias in col_aliases:
            na = _norm_key(alias)
            if na in norm_lookup:
                matched_col = norm_lookup[na]
                break
            for nk, orig in norm_lookup.items():
                if nk.endswith(f"_{na}") or (len(na) >= 5 and na in nk):
                    matched_col = orig
                    break
            if matched_col is not None:
                break
        if matched_col is not None:
            series = pd.to_numeric(df[matched_col], errors="coerce").dropna().abs()
            if not series.empty:
                return val * 100.0 if float(series.max()) <= threshold else val
    return val * 100.0 if abs(val) <= threshold else val


def _extract_industry(stock: Any, source: str, errors_out: list[str]) -> str | None:
    """Lấy thông tin ngành từ company.overview(), ghi nhận lỗi nếu thất bại."""
    try:
        ov = stock.company.overview()
    except Exception as exc:
        errors_out.append(_format_exc(f"overview:{source}.company.overview", exc))
        return None

    if ov is None or not isinstance(ov, pd.DataFrame) or ov.empty:
        return None

    try:
        ov = _flatten_columns(ov)
        lookup = {_norm_key(c): c for c in ov.columns}
        candidates = (
            "industry",
            "icb_name3",
            "icb_name2",
            "icb_name4",
            "ngành",
            "nganh",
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
        errors_out.append(_format_exc(f"overview:{source}.parse", exc))
    return None


def _safe_call_finance(
    func: Callable[..., Any],
    label: str,
    errors_out: list[str],
    **kwargs: Any,
) -> pd.DataFrame | None:
    """Gọi hàm tài chính vnstock linh hoạt theo tham số hỗ trợ ở từng phiên bản."""
    try:
        res = func(**kwargs)
        if isinstance(res, pd.DataFrame) and not res.empty:
            return res
        errors_out.append(f"[{label}] Trả về DataFrame rỗng")
        return None
    except TypeError:
        simplified = {k: v for k, v in kwargs.items() if k == "period"}
        try:
            res = func(**simplified)
            if isinstance(res, pd.DataFrame) and not res.empty:
                return res
            errors_out.append(f"[{label}] Trả về DataFrame rỗng")
            return None
        except Exception as exc:
            errors_out.append(_format_exc(label, exc))
            return None
    except Exception as exc:
        errors_out.append(_format_exc(label, exc))
        return None


def _fetch_finance_with_fallback(
    symbol: str,
    method_name: str,
    errors_out: list[str],
    stocks_cache: dict[str, Any | None],
) -> tuple[pd.DataFrame | None, str | None]:
    """Thử gọi stock.finance.<method_name> theo thứ tự nguồn ưu tiên (VCI -> TCBS -> MSN)."""
    for src in _get_sources():
        if src not in stocks_cache:
            stocks_cache[src] = _get_vnstock_stock(symbol, source=src, errors_out=errors_out)
        stock = stocks_cache[src]
        if stock is None:
            continue

        try:
            finance_obj = getattr(stock, "finance", None)
            method = getattr(finance_obj, method_name, None) if finance_obj is not None else None
            if method is None:
                errors_out.append(f"[finance:{src}.{method_name}] Nguồn không hỗ trợ hàm này")
                continue
        except Exception as exc:
            errors_out.append(_format_exc(f"finance:{src}.{method_name}", exc))
            continue

        df = _safe_call_finance(
            method,
            label=f"finance:{src}.{method_name}",
            errors_out=errors_out,
            period="year",
            lang="en",
            dropna=True,
        )
        if df is not None and not df.empty:
            return df, src
    return None, None


@_cached(ttl=CACHE_TTL)
def get_financial_summary(ticker: str) -> dict[str, Any]:
    """Lấy tóm tắt chỉ số tài chính theo hợp đồng khóa cứng (ưu tiên VCI, dự phòng TCBS/MSN)."""
    symbol = _normalize_ticker(ticker)
    summary = _empty_financial_summary(symbol)
    errors: list[str] = []

    if not _is_valid_ticker(symbol):
        _record_errors(symbol, "finance", [f"[finance] Mã không hợp lệ: {ticker!r}"])
        return summary

    stocks_cache: dict[str, Any | None] = {}

    # 1. Ngành (thử theo thứ tự nguồn)
    for src in _get_sources():
        if src not in stocks_cache:
            stocks_cache[src] = _get_vnstock_stock(symbol, source=src, errors_out=errors)
        stock = stocks_cache[src]
        if stock is None:
            continue
        industry = _extract_industry(stock, src, errors)
        if industry:
            summary["industry"] = industry
            break

    # 2. Chỉ số tài chính (ratio) — hỗ trợ cả tên cột phẳng (TCBS) & MultiIndex (VCI)
    ratio_aliases = {
        "pe": ["price_to_earning", "p_e", "p/e", "pe"],
        "pb": ["price_to_book", "p_b", "p/b", "pb"],
        "roe": ["roe", "return_on_equity", "roe_%"],
        "roa": ["roa", "return_on_assets", "roa_%"],
        "eps": ["earning_per_share", "eps_vnd", "eps"],
        "bvps": ["book_value_per_share", "bvps_vnd", "bvps"],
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
            "debt_equity",
            "d_e",
            "nợ_trên_vốn_chủ_sở_hữu",
            "no_tren_von_chu_so_huu",
        ],
        "dividend_yield": [
            "dividend_yield",
            "dividend",
            "ty_suat_co_tuc",
            "tỷ_suất_cổ_tức",
            "cổ_tức",
        ],
    }

    ratio_df, ratio_src = _fetch_finance_with_fallback(symbol, "ratio", errors, stocks_cache)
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
            errors.append(_format_exc(f"finance:{ratio_src}.ratio.parse", exc))
            logger.warning("Lỗi đọc bảng ratio %s (%s): %s", symbol, ratio_src, exc)

    # 3. Kết quả kinh doanh (income_statement)
    income_aliases = {
        "revenue": [
            "net_sales",
            "net_revenue",
            "revenue",
            "revenue_bn_vnd",
            "is_net_revenue",
            "doanh_thu_thuần",
            "doanh_thu_thuan",
            "doanh_thu",
            "tổng_thu_nhập_hoạt_động",
        ],
        "net_profit": [
            "attribute_to_parent_company",
            "attributable_to_parent_company",
            "net_profit_for_the_year",
            "net_profit_after_tax",
            "post_tax_profit",
            "is_net_profit_after_tax",
            "net_profit",
            "lợi_nhuận_sau_thuế_của_cổ_đông_công_ty_mẹ",
            "lợi_nhuận_sau_thuế",
            "loi_nhuan_sau_thue",
            "lợi_nhuận_ròng",
        ],
    }
    income_unit: str | None = None
    income_df, income_src = _fetch_finance_with_fallback(symbol, "income_statement", errors, stocks_cache)
    if income_df is not None:
        try:
            if _is_tidy_format(income_df):
                extracted, income_unit = _extract_from_tidy_df(income_df, income_aliases)
            else:
                extracted, _ = _extract_from_wide_df(income_df, income_aliases)
            summary["revenue"] = extracted.get("revenue")
            summary["net_profit"] = extracted.get("net_profit")
        except Exception as exc:
            errors.append(_format_exc(f"finance:{income_src}.income_statement.parse", exc))
            logger.warning("Lỗi đọc báo cáo KQKD %s (%s): %s", symbol, income_src, exc)

    # 4. Bảng cân đối kế toán (balance_sheet)
    balance_aliases = {
        "total_debt": [
            "total_debt",
            "debt",
            "bs_total_debt",
            "liabilities",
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
            "owners_equity",
            "owner_s_equity",
            "total_equity",
            "equity",
            "bs_equity",
            "vốn_chủ_sở_hữu",
            "von_chu_so_huu",
        ],
    }
    balance_unit: str | None = None
    balance_df, balance_src = _fetch_finance_with_fallback(symbol, "balance_sheet", errors, stocks_cache)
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
            errors.append(_format_exc(f"finance:{balance_src}.balance_sheet.parse", exc))
            logger.warning("Lỗi đọc bảng CĐKT %s (%s): %s", symbol, balance_src, exc)

    # 5. Quy đổi thống nhất đơn vị tiền tệ quy mô lớn (doanh thu, LNST, nợ, VCSH) về VND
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

    _record_errors(symbol, "finance", errors)
    return summary
