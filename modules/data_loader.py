"""Direct HTTP data loader using only requests + pandas (DNSE / VNDirect / TCBS public APIs)."""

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
import requests

from config import CACHE_TTL, FALLBACK_SOURCES, VALID_PERIODS

logger = logging.getLogger(__name__)

_PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
_TICKER_PATTERN = re.compile(r"^[A-Z0-9]{2,10}$")
_HTTP_TIMEOUT = 12

_BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

# Cache lưu theo khóa (module, qualname, args, sorted_kwargs) -> (expire_ts, value)
_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()

# Lưu chi tiết lỗi kỹ thuật gần nhất theo từng mã (để UI hiển thị debug rõ ràng)
_LAST_ERRORS: dict[str, dict[str, list[str]]] = {}
_ERRORS_LOCK = threading.Lock()


def _record_errors(ticker: str, bucket: str, errors_list: list[str]) -> None:
    """Lưu danh sách lỗi gần nhất cho một mã và nhóm dữ liệu (price/finance)."""
    sym = _normalize_ticker(ticker)
    with _ERRORS_LOCK:
        entry = _LAST_ERRORS.setdefault(sym, {})
        entry[bucket] = list(errors_list)


def get_last_errors(ticker: str | None = None) -> list[str]:
    """Trả về danh sách lỗi kỹ thuật gần nhất cho UI debug."""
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


def get_data_source_info() -> str:
    """Mô tả nguồn dữ liệu HTTP API đang dùng."""
    sources = " -> ".join(FALLBACK_SOURCES)
    return f"HTTP API trực tiếp (requests {requests.__version__}): {sources}"


def _format_exc(prefix: str, exc: Exception) -> str:
    """Định dạng ngắn gọn exception để hiển thị debug."""
    short = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return f"[{prefix}] {short}"


def _http_get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    referer: str | None = None,
    label: str = "http",
    errors_out: list[str] | None = None,
) -> Any | None:
    """Gọi HTTP GET kèm User-Agent trình duyệt và trả về JSON, ghi nhận lỗi gốc nếu thất bại."""
    headers = dict(_BASE_HEADERS)
    if referer:
        headers["Referer"] = referer
        headers["Origin"] = referer.rstrip("/")
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=_HTTP_TIMEOUT)
        if resp.status_code != 200:
            body_preview = (resp.text or "").strip().replace("\n", " ")[:250]
            msg = f"[{label}] HTTP {resp.status_code} ({resp.reason or 'error'}) | body={body_preview}"
            logger.warning("%s: %s", msg, url)
            if errors_out is not None:
                errors_out.append(msg)
            return None
        try:
            return resp.json()
        except ValueError as exc:
            body_preview = (resp.text or "").strip().replace("\n", " ")[:250]
            msg = f"[{label}] Lỗi parse JSON: {exc} | body={body_preview}"
            logger.warning("%s: %s", msg, url)
            if errors_out is not None:
                errors_out.append(msg)
            return None
    except Exception as exc:
        msg = _format_exc(label, exc)
        logger.warning("%s: %s", msg, url)
        if errors_out is not None:
            errors_out.append(msg)
        return None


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

            # Nếu dữ liệu rỗng / lỗi, cache ngắn 30 giây để tránh spam API nhưng vẫn sớm thử lại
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


def _period_to_dates(period: str) -> tuple[dt.date, dt.date]:
    """Chuyển mã khoảng thời gian sang cặp (start_date, end_date)."""
    today = dt.date.today()
    p = (period or "1Y").strip().upper()
    if p not in VALID_PERIODS:
        p = "1Y"

    days_map = {
        "1W": 10,     # dư vài ngày nghỉ cuối tuần/lễ
        "1M": 32,
        "3M": 95,
        "6M": 185,
        "1Y": 370,
        "2Y": 740,
        "5Y": 1835,
    }
    if p == "MAX":
        start_date = dt.date(2005, 1, 1)
    else:
        start_date = today - dt.timedelta(days=days_map.get(p, 370))
    return start_date, today


def _date_to_unix(d: dt.date, end_of_day: bool = False) -> int:
    """Chuyển dt.date sang Unix timestamp (giây)."""
    hour, minute, second = (23, 59, 59) if end_of_day else (0, 0, 0)
    combined = dt.datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=dt.timezone.utc)
    return int(combined.timestamp())


def _finalize_price_df(df: pd.DataFrame, period_key: str) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu, sắp xếp, bỏ trùng và quy đổi giá về VND."""
    if df is None or df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return _empty_price_df()

    out = df.copy()
    for col in _PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan") if col != "Date" else pd.NaT

    out = out[_PRICE_COLUMNS].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    for num_col in ("Open", "High", "Low", "Close", "Volume"):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce").astype("float64")

    out = out.dropna(subset=["Date", "Close"])
    if out.empty:
        return _empty_price_df()

    if getattr(out["Date"].dt, "tz", None) is not None:
        out["Date"] = out["Date"].dt.tz_convert(None)

    out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    if period_key == "1W" and len(out) > 7:
        cutoff = out["Date"].max() - pd.Timedelta(days=7)
        out = out[out["Date"] >= cutoff].reset_index(drop=True)

    # DNSE/Entrade, VNDirect và TCBS thường trả đơn vị nghìn đồng (vd: 27.5 -> 27,500 đ)
    median_close = _safe_float(out["Close"].median())
    if median_close is not None and 0 < median_close < 1000:
        for price_col in ("Open", "High", "Low", "Close"):
            out[price_col] = out[price_col] * 1000.0

    return out


def _fetch_price_dnse(symbol: str, start_d: dt.date, end_d: dt.date, errors: list[str]) -> pd.DataFrame:
    """Lấy lịch sử giá từ DNSE / Entrade chart-api v2."""
    url = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"
    params = {
        "from": _date_to_unix(start_d),
        "to": _date_to_unix(end_d, end_of_day=True),
        "symbol": symbol,
        "resolution": "1D",
    }
    data = _http_get_json(
        url,
        params=params,
        referer="https://banggia.dnse.com.vn/",
        label="price:DNSE",
        errors_out=errors,
    )
    if not isinstance(data, dict) or not data.get("t") or not data.get("c"):
        errors.append("[price:DNSE] Không có dữ liệu OHLC trả về")
        return _empty_price_df()

    try:
        dates = pd.to_datetime(data["t"], unit="s", errors="coerce")
        return pd.DataFrame(
            {
                "Date": dates,
                "Open": data.get("o", []),
                "High": data.get("h", []),
                "Low": data.get("l", []),
                "Close": data.get("c", []),
                "Volume": data.get("v", []),
            }
        )
    except Exception as exc:
        errors.append(_format_exc("price:DNSE.parse", exc))
        return _empty_price_df()


def _fetch_price_vndirect(symbol: str, start_d: dt.date, end_d: dt.date, errors: list[str]) -> pd.DataFrame:
    """Lấy lịch sử giá từ VNDirect Finfo API v4."""
    url = "https://finfo-api.vndirect.com.vn/v4/stock_prices"
    params = {
        "sort": "date",
        "size": 9999,
        "page": 1,
        "q": f"code:{symbol}~date:gte:{start_d.isoformat()}~date:lte:{end_d.isoformat()}",
    }
    data = _http_get_json(
        url,
        params=params,
        referer="https://dstock.vndirect.com.vn/",
        label="price:VNDirect",
        errors_out=errors,
    )
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        errors.append("[price:VNDirect] Danh sách data rỗng")
        return _empty_price_df()

    try:
        raw = pd.DataFrame(rows)
        return pd.DataFrame(
            {
                "Date": raw.get("date"),
                "Open": raw.get("adOpen", raw.get("open")),
                "High": raw.get("adHigh", raw.get("high")),
                "Low": raw.get("adLow", raw.get("low")),
                "Close": raw.get("adClose", raw.get("close")),
                "Volume": raw.get("nmVolume", raw.get("volume")),
            }
        )
    except Exception as exc:
        errors.append(_format_exc("price:VNDirect.parse", exc))
        return _empty_price_df()


def _fetch_price_tcbs(symbol: str, start_d: dt.date, end_d: dt.date, errors: list[str]) -> pd.DataFrame:
    """Lấy lịch sử giá từ TCBS stock-insight API."""
    url = "https://apipubaws.tcbs.com.vn/stock-insight/v1/stock/bars-long-term"
    params = {
        "ticker": symbol,
        "type": "stock",
        "resolution": "D",
        "from": _date_to_unix(start_d),
        "to": _date_to_unix(end_d, end_of_day=True),
    }
    data = _http_get_json(
        url,
        params=params,
        referer="https://tcinvest.tcbs.com.vn/",
        label="price:TCBS",
        errors_out=errors,
    )
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        errors.append("[price:TCBS] Danh sách data rỗng")
        return _empty_price_df()

    try:
        raw = pd.DataFrame(rows)
        return pd.DataFrame(
            {
                "Date": raw.get("tradingDate"),
                "Open": raw.get("open"),
                "High": raw.get("high"),
                "Low": raw.get("low"),
                "Close": raw.get("close"),
                "Volume": raw.get("volume"),
            }
        )
    except Exception as exc:
        errors.append(_format_exc("price:TCBS.parse", exc))
        return _empty_price_df()


@_cached(ttl=CACHE_TTL)
def get_stock_history(ticker: str, period: str = "1Y") -> pd.DataFrame:
    """Lấy lịch sử giá cổ phiếu qua HTTP API công khai (DNSE -> VNDirect -> TCBS)."""
    symbol = _normalize_ticker(ticker)
    errors: list[str] = []
    if not _is_valid_ticker(symbol):
        _record_errors(symbol, "price", [f"[price] Mã không hợp lệ: {ticker!r}"])
        return _empty_price_df()

    period_key = (period or "1Y").strip().upper()
    if period_key not in VALID_PERIODS:
        period_key = "1Y"

    start_d, end_d = _period_to_dates(period_key)

    for name, fetcher in (
        ("DNSE", _fetch_price_dnse),
        ("VNDirect", _fetch_price_vndirect),
        ("TCBS", _fetch_price_tcbs),
    ):
        raw_df = fetcher(symbol, start_d, end_d, errors)
        if not raw_df.empty:
            final_df = _finalize_price_df(raw_df, period_key)
            if not final_df.empty:
                _record_errors(symbol, "price", [])
                return final_df
            errors.append(f"[price:{name}] Dữ liệu sau chuẩn hóa rỗng")

    _record_errors(symbol, "price", errors)
    return _empty_price_df()


def _scale_percent(val: float | None, series_vals: list[float], threshold: float = 1.5) -> float | None:
    """Quy đổi tỷ lệ thập phân (0.25) sang phần trăm (25.0) nếu cả chuỗi nằm trong thang thập phân."""
    if val is None:
        return None
    valid = [abs(x) for x in series_vals if x is not None]
    if valid:
        return val * 100.0 if max(valid) <= threshold else val
    return val * 100.0 if abs(val) <= threshold else val


def _sort_latest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sắp xếp danh sách kỳ báo cáo theo năm/ngày báo cáo giảm dần (mới nhất lên đầu)."""

    def _key(r: dict[str, Any]) -> tuple[int, int, str]:
        yr = int(_safe_float(r.get("year")) or _safe_float(r.get("yearReport")) or 0)
        qtr = int(_safe_float(r.get("quarter")) or _safe_float(r.get("lengthReport")) or 0)
        rdate = str(r.get("reportDate") or "")
        return (yr, qtr, rdate)

    try:
        return sorted((r for r in rows if isinstance(r, dict)), key=_key, reverse=True)
    except Exception:
        return [r for r in rows if isinstance(r, dict)]


def _pick_from_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> tuple[float | None, list[float]]:
    """Lấy giá trị hợp lệ mới nhất và toàn bộ chuỗi lịch sử cho một chỉ số."""
    series: list[float] = []
    first_val: float | None = None
    for row in rows:
        for k in keys:
            if k in row:
                fval = _safe_float(row.get(k))
                if fval is not None:
                    series.append(fval)
                    if first_val is None:
                        first_val = fval
                    break
    return first_val, series


def _fill_from_tcbs(symbol: str, summary: dict[str, Any], errors: list[str]) -> None:
    """Lấy thông tin công ty, chỉ số tài chính, KQKD và CĐKT từ TCBS REST API."""
    referer = "https://tcinvest.tcbs.com.vn/"

    # 1. Overview (ngành)
    ov = _http_get_json(
        f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{symbol}/overview",
        referer=referer,
        label="finance:TCBS.overview",
        errors_out=errors,
    )
    if isinstance(ov, dict):
        ind = ov.get("industry") or ov.get("industryEn") or ov.get("sector")
        if ind and str(ind).strip():
            summary["industry"] = str(ind).strip()

    # 2. Financial Ratios (yearly=1)
    ratios = _http_get_json(
        f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/finance/{symbol}/financialratio",
        params={"yearly": 1, "isAll": "true"},
        referer=referer,
        label="finance:TCBS.ratio",
        errors_out=errors,
    )
    if isinstance(ratios, list) and ratios:
        rows = _sort_latest(ratios)
        summary["pe"], _ = _pick_from_rows(rows, ("priceToEarning", "pe"))
        summary["pb"], _ = _pick_from_rows(rows, ("priceToBook", "pb"))
        summary["eps"], _ = _pick_from_rows(rows, ("earningPerShare", "eps"))
        summary["bvps"], _ = _pick_from_rows(rows, ("bookValuePerShare", "bvps"))
        summary["debt_to_equity"], _ = _pick_from_rows(rows, ("debtOnEquity", "debtToEquity"))

        roe_val, roe_series = _pick_from_rows(rows, ("roe",))
        roa_val, roa_series = _pick_from_rows(rows, ("roa",))
        nm_val, nm_series = _pick_from_rows(rows, ("postTaxMargin", "netProfitMargin"))
        div_val, div_series = _pick_from_rows(rows, ("dividend", "dividendYield"))

        summary["roe"] = _scale_percent(roe_val, roe_series, threshold=1.5)
        summary["roa"] = _scale_percent(roa_val, roa_series, threshold=1.0)
        summary["net_margin"] = _scale_percent(nm_val, nm_series, threshold=1.5)
        summary["dividend_yield"] = _scale_percent(div_val, div_series, threshold=0.5)

    # 3. Income Statement (yearly=1)
    inc = _http_get_json(
        f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/finance/{symbol}/incomestatement",
        params={"yearly": 1, "isAll": "true"},
        referer=referer,
        label="finance:TCBS.income",
        errors_out=errors,
    )
    if isinstance(inc, list) and inc:
        rows = _sort_latest(inc)
        summary["revenue"], _ = _pick_from_rows(rows, ("revenue", "netRevenue"))
        summary["net_profit"], _ = _pick_from_rows(rows, ("postTaxProfit", "netProfit", "attributeToParentCompany"))

    # 4. Balance Sheet (yearly=1)
    bs = _http_get_json(
        f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/finance/{symbol}/balancesheet",
        params={"yearly": 1, "isAll": "true"},
        referer=referer,
        label="finance:TCBS.balance",
        errors_out=errors,
    )
    if isinstance(bs, list) and bs:
        rows = _sort_latest(bs)
        t_debt, _ = _pick_from_rows(rows, ("totalDebt", "debt"))
        if t_debt is None:
            s_debt, _ = _pick_from_rows(rows, ("shortDebt", "shortTermDebt"))
            l_debt, _ = _pick_from_rows(rows, ("longDebt", "longTermDebt"))
            if s_debt is not None or l_debt is not None:
                t_debt = (s_debt or 0.0) + (l_debt or 0.0)
        summary["total_debt"] = t_debt
        summary["equity"], _ = _pick_from_rows(rows, ("equity", "ownersEquity"))

    # TCBS báo cáo KQKD / CĐKT thường tính bằng tỷ VND -> quy đổi thống nhất về VND
    money_keys = ("revenue", "net_profit", "total_debt", "equity")
    mags = [abs(summary[k]) for k in money_keys if summary[k] is not None and summary[k] != 0]
    if mags and max(mags) < 1e8:
        for k in money_keys:
            if summary[k] is not None:
                summary[k] = summary[k] * 1e9


def _fill_from_vndirect(symbol: str, summary: dict[str, Any], errors: list[str]) -> None:
    """Dự phòng lấy thông tin công ty và chỉ số tài chính từ VNDirect Finfo API v4."""
    referer = "https://dstock.vndirect.com.vn/"

    # 1. Ngành (nếu còn thiếu)
    if not summary.get("industry"):
        prof = _http_get_json(
            "https://finfo-api.vndirect.com.vn/v4/company_profiles",
            params={"q": f"code:{symbol}", "size": 1},
            referer=referer,
            label="finance:VNDirect.profile",
            errors_out=errors,
        )
        rows = prof.get("data") if isinstance(prof, dict) else None
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            ind = rows[0].get("industryName") or rows[0].get("icbName") or rows[0].get("sector")
            if ind and str(ind).strip():
                summary["industry"] = str(ind).strip()

    if not summary.get("industry"):
        stocks_info = _http_get_json(
            "https://finfo-api.vndirect.com.vn/stocks",
            params={"q": f"code:{symbol}"},
            referer=referer,
            label="finance:VNDirect.stocks",
            errors_out=errors,
        )
        rows = stocks_info.get("data") if isinstance(stocks_info, dict) else None
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            ind = rows[0].get("industryName") or rows[0].get("floor")
            if ind and str(ind).strip():
                summary["industry"] = str(ind).strip()

    # 2. Ratios (hỗ trợ cả dạng bảng ngang lẫn dạng itemCode/value)
    needs_ratio = any(
        summary.get(k) is None
        for k in ("pe", "pb", "roe", "roa", "eps", "bvps", "net_margin", "debt_to_equity", "dividend_yield")
    )
    if not needs_ratio:
        return

    res = _http_get_json(
        "https://finfo-api.vndirect.com.vn/v4/ratios",
        params={"q": f"code:{symbol}", "size": 100, "page": 1, "sort": "-reportDate"},
        referer=referer,
        label="finance:VNDirect.ratios",
        errors_out=errors,
    )
    rows = res.get("data") if isinstance(res, dict) else None
    if not isinstance(rows, list) or not rows:
        return

    sorted_rows = _sort_latest(rows)
    sample = sorted_rows[0]

    # Trường hợp A: dạng dọc {ratioCode / itemCode, value}
    if "value" in sample and ("ratioCode" in sample or "itemCode" in sample):
        code_map: dict[str, tuple[str, ...]] = {
            "pe": ("PRICE_TO_EARNINGS", "PE", "51001"),
            "pb": ("PRICE_TO_BOOK", "PB", "51002"),
            "roe": ("ROEA_TR_AVG5Q", "ROE", "52002"),
            "roa": ("ROAA_TR_AVG5Q", "ROA", "52001"),
            "eps": ("EPS_TR", "EPS", "51003"),
            "bvps": ("BVPS_CR", "BVPS", "51004"),
            "net_margin": ("NET_PROFIT_MARGIN", "ROS", "52006"),
            "debt_to_equity": ("DEBT_TO_EQUITY", "D_TO_E", "53002"),
            "dividend_yield": ("DIVIDEND_YIELD", "51006"),
        }
        for target_key, codes in code_map.items():
            if summary.get(target_key) is not None:
                continue
            code_set = {c.upper() for c in codes}
            vals: list[float] = []
            for r in sorted_rows:
                rc = str(r.get("ratioCode") or "").strip().upper()
                ic = str(r.get("itemCode") or "").strip().upper()
                if rc in code_set or ic in code_set:
                    fval = _safe_float(r.get("value"))
                    if fval is not None:
                        vals.append(fval)
            if vals:
                val = vals[0]
                if target_key in ("roe", "roa", "net_margin"):
                    val = _scale_percent(val, vals, threshold=1.5)
                elif target_key == "dividend_yield":
                    val = _scale_percent(val, vals, threshold=0.5)
                summary[target_key] = val
        return

    # Trường hợp B: dạng ngang {priceToEarning, priceToBook, roe, ...}
    if summary.get("pe") is None:
        summary["pe"], _ = _pick_from_rows(sorted_rows, ("priceToEarning", "pe"))
    if summary.get("pb") is None:
        summary["pb"], _ = _pick_from_rows(sorted_rows, ("priceToBook", "pb"))
    if summary.get("eps") is None:
        summary["eps"], _ = _pick_from_rows(sorted_rows, ("earningPerShare", "eps"))
    if summary.get("bvps") is None:
        summary["bvps"], _ = _pick_from_rows(sorted_rows, ("bookValuePerShare", "bvps"))
    if summary.get("debt_to_equity") is None:
        summary["debt_to_equity"], _ = _pick_from_rows(sorted_rows, ("debtOnEquity", "debtToEquity"))

    if summary.get("roe") is None:
        val, ser = _pick_from_rows(sorted_rows, ("roe",))
        summary["roe"] = _scale_percent(val, ser, threshold=1.5)
    if summary.get("roa") is None:
        val, ser = _pick_from_rows(sorted_rows, ("roa",))
        summary["roa"] = _scale_percent(val, ser, threshold=1.0)
    if summary.get("net_margin") is None:
        val, ser = _pick_from_rows(sorted_rows, ("netProfitMargin", "postTaxMargin"))
        summary["net_margin"] = _scale_percent(val, ser, threshold=1.5)
    if summary.get("dividend_yield") is None:
        val, ser = _pick_from_rows(sorted_rows, ("dividendYield", "dividend"))
        summary["dividend_yield"] = _scale_percent(val, ser, threshold=0.5)


@_cached(ttl=CACHE_TTL)
def get_financial_summary(ticker: str) -> dict[str, Any]:
    """Lấy tóm tắt các chỉ số tài chính theo hợp đồng khóa cứng qua HTTP API trực tiếp."""
    symbol = _normalize_ticker(ticker)
    summary = _empty_financial_summary(symbol)
    errors: list[str] = []

    if not _is_valid_ticker(symbol):
        _record_errors(symbol, "finance", [f"[finance] Mã không hợp lệ: {ticker!r}"])
        return summary

    # Ưu tiên TCBS REST API, sau đó tự bù phần thiếu bằng VNDirect REST API
    _fill_from_tcbs(symbol, summary, errors)

    numeric_keys = (
        "pe",
        "pb",
        "roe",
        "roa",
        "eps",
        "bvps",
        "revenue",
        "net_profit",
        "net_margin",
        "debt_to_equity",
        "dividend_yield",
    )
    if not summary.get("industry") or any(summary.get(k) is None for k in numeric_keys):
        _fill_from_vndirect(symbol, summary, errors)

    # Tính bù chỉ số còn thiếu (chặn chia cho 0)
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

    # Chỉ giữ danh sách lỗi nếu thực sự vẫn thiếu dữ liệu số
    if any(summary.get(k) is not None for k in numeric_keys):
        _record_errors(symbol, "finance", [])
    else:
        _record_errors(symbol, "finance", errors)

    return summary
