"""Pure financial metrics computation and HTML table rendering (no API calls)."""

from __future__ import annotations

import html
import math
from typing import Any

import pandas as pd

# P/E tham chiếu theo nhóm ngành thị trường Việt Nam (dùng để so sánh định giá tương đối)
_INDUSTRY_PE_MAP: list[tuple[tuple[str, ...], float]] = [
    (("ngân hàng", "bank"), 9.5),
    (("bất động sản", "real estate"), 14.0),
    (("thép", "kim loại", "steel", "metal"), 11.5),
    (("công nghệ", "software", "technology", "it"), 22.0),
    (("thực phẩm", "đồ uống", "food", "beverage", "consumer staples"), 18.0),
    (("bán lẻ", "retail"), 16.5),
    (("chứng khoán", "broker", "financial services"), 12.5),
    (("dầu khí", "năng lượng", "oil", "gas", "energy"), 12.0),
    (("điện", "utility", "power"), 13.0),
    (("dược", "y tế", "pharma", "health"), 19.0),
    (("xây dựng", "vật liệu", "construction", "material"), 12.5),
    (("vận tải", "cảng", "logistics", "transport"), 13.5),
]
_DEFAULT_INDUSTRY_PE = 15.0


def _clean_float(val: Any) -> float | None:
    """Chuyển sang float hợp lệ, trả None cho None/NaN/inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return fval


def _safe_div(num: float | None, den: float | None) -> float | None:
    """Chia hai số an toàn, chặn chia cho 0 và giá trị None."""
    if num is None or den is None or den == 0:
        return None
    result = num / den
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def get_industry_pe(industry: str | None) -> float:
    """Trả về P/E tham chiếu ngành (mặc định 15.0 theo chuẩn Graham/Buffett)."""
    if not industry or not isinstance(industry, str):
        return _DEFAULT_INDUSTRY_PE
    low = industry.strip().lower()
    for keywords, pe_ref in _INDUSTRY_PE_MAP:
        if any(kw in low for kw in keywords):
            return pe_ref
    return _DEFAULT_INDUSTRY_PE


def fmt(val: Any, decimals: int = 2, suffix: str = "", style: str = "number") -> str:
    """Định dạng số an toàn; trả về '—' khi None hoặc không hợp lệ."""
    fval = _clean_float(val)
    if fval is None:
        return "—"

    if style == "vnd":
        return f"{fval:,.0f} đ"

    if style == "billion":
        bil = fval / 1e9 if abs(fval) >= 1e7 else fval
        if abs(bil) >= 1000:
            return f"{bil:,.0f} tỷ đ"
        return f"{bil:,.1f} tỷ đ"

    if style == "percent":
        return f"{fval:,.{decimals}f}%"

    if style == "multiple":
        return f"{fval:,.{decimals}f}x"

    return f"{fval:,.{decimals}f}{suffix}"


def compute_metrics(ticker: str, price_df: pd.DataFrame | None, fin: dict[str, Any] | None) -> dict[str, Any]:
    """Tính toán bộ chỉ số hoàn chỉnh theo hợp đồng dữ liệu khóa cứng."""
    fin = fin if isinstance(fin, dict) else {}
    sym = (ticker or fin.get("ticker") or "").strip().upper()
    industry = fin.get("industry")

    current_price: float | None = None
    if price_df is not None and isinstance(price_df, pd.DataFrame) and not price_df.empty:
        if "Close" in price_df.columns:
            closes = pd.to_numeric(price_df["Close"], errors="coerce").dropna()
            if not closes.empty:
                current_price = _clean_float(closes.iloc[-1])

    pe = _clean_float(fin.get("pe"))
    pb = _clean_float(fin.get("pb"))
    roe = _clean_float(fin.get("roe"))
    roa = _clean_float(fin.get("roa"))
    eps = _clean_float(fin.get("eps"))
    bvps = _clean_float(fin.get("bvps"))
    revenue = _clean_float(fin.get("revenue"))
    net_profit = _clean_float(fin.get("net_profit"))
    net_margin = _clean_float(fin.get("net_margin"))
    total_debt = _clean_float(fin.get("total_debt"))
    equity = _clean_float(fin.get("equity"))
    debt_to_equity = _clean_float(fin.get("debt_to_equity"))
    dividend_yield = _clean_float(fin.get("dividend_yield"))

    # Tính bù có bảo vệ chia 0 và None
    if pe is None and current_price is not None and eps is not None and eps > 0:
        pe = _safe_div(current_price, eps)

    if pb is None and current_price is not None and bvps is not None and bvps > 0:
        pb = _safe_div(current_price, bvps)

    if net_margin is None and net_profit is not None and revenue is not None and revenue > 0:
        ratio = _safe_div(net_profit, revenue)
        net_margin = ratio * 100.0 if ratio is not None else None

    if debt_to_equity is None and total_debt is not None and equity is not None and equity > 0:
        debt_to_equity = _safe_div(total_debt, equity)

    # Quy tắc hợp đồng: fair_value = eps * 15 nếu eps > 0
    fair_value = (eps * 15.0) if (eps is not None and eps > 0) else None
    industry_pe = get_industry_pe(industry)

    return {
        "ticker": sym,
        "industry": industry,
        "current_price": current_price,
        "pe": pe,
        "pb": pb,
        "roe": roe,
        "roa": roa,
        "eps": eps,
        "bvps": bvps,
        "revenue": revenue,
        "net_profit": net_profit,
        "net_margin": net_margin,
        "debt_to_equity": debt_to_equity,
        "dividend_yield": dividend_yield,
        "fair_value": fair_value,
        "industry_pe": industry_pe,
    }


def _badge(label: str, tone: str) -> str:
    """Tạo nhãn màu nhỏ trong bảng HTML."""
    palette = {
        "good": ("rgba(34,197,94,0.16)", "#4ade80"),
        "warn": ("rgba(250,204,21,0.16)", "#facc15"),
        "bad": ("rgba(239,68,68,0.16)", "#f87171"),
        "neutral": ("rgba(148,163,184,0.16)", "#cbd5e1"),
    }
    bg, fg = palette.get(tone, palette["neutral"])
    return (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;'
        f'font-size:11px;font-weight:600;background:{bg};color:{fg};">{html.escape(label)}</span>'
    )


def _eval_pe(pe: float | None, ind_pe: float | None) -> str:
    if pe is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if pe <= 0:
        return _badge("Lỗ / âm", "bad")
    ref = ind_pe if (ind_pe is not None and ind_pe > 0) else _DEFAULT_INDUSTRY_PE
    if pe <= ref * 0.9:
        return _badge("Hấp dẫn", "good")
    if pe <= ref * 1.2:
        return _badge("Hợp lý", "warn")
    return _badge("Định giá cao", "bad")


def _eval_pb(pb: float | None) -> str:
    if pb is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if pb <= 1.5:
        return _badge("Rẻ", "good")
    if pb <= 3.0:
        return _badge("Trung bình", "warn")
    return _badge("Cao", "bad")


def _eval_roe(roe: float | None) -> str:
    if roe is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if roe >= 15.0:
        return _badge("Chuẩn Buffett (≥15%)", "good")
    if roe >= 10.0:
        return _badge("Khá", "warn")
    return _badge("Thấp", "bad")


def _eval_margin(margin: float | None) -> str:
    if margin is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if margin >= 15.0:
        return _badge("Biên dày", "good")
    if margin >= 5.0:
        return _badge("Ổn định", "warn")
    return _badge("Biên mỏng", "bad")


def _eval_de(de: float | None) -> str:
    if de is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if de <= 0.5:
        return _badge("Rất an toàn", "good")
    if de <= 1.5:
        return _badge("Trung bình", "warn")
    return _badge("Đòn bẩy cao", "bad")


def _eval_fair_value(current: float | None, fair: float | None) -> str:
    if current is None or fair is None or current <= 0:
        return _badge("Không đủ dữ liệu", "neutral")
    diff_pct = ((fair - current) / current) * 100.0
    if diff_pct >= 15.0:
        return _badge(f"Dưới giá trị (+{diff_pct:.1f}%)", "good")
    if diff_pct >= -10.0:
        return _badge(f"Sát giá trị ({diff_pct:+.1f}%)", "warn")
    return _badge(f"Trên giá trị ({diff_pct:+.1f}%)", "bad")


def _eval_div(div_yield: float | None) -> str:
    if div_yield is None:
        return _badge("Thiếu dữ liệu", "neutral")
    if div_yield >= 4.0:
        return _badge("Cổ tức tốt", "good")
    if div_yield > 0:
        return _badge("Có cổ tức", "warn")
    return _badge("Không chia", "neutral")


def metrics_table_html(m: dict[str, Any]) -> str:
    """Render bảng HTML dark-mode nhóm 3 mục theo phong cách đầu tư giá trị Buffett."""
    m = m if isinstance(m, dict) else {}

    pe = _clean_float(m.get("pe"))
    ind_pe = _clean_float(m.get("industry_pe"))
    pb = _clean_float(m.get("pb"))
    eps = _clean_float(m.get("eps"))
    bvps = _clean_float(m.get("bvps"))
    current_price = _clean_float(m.get("current_price"))
    fair_value = _clean_float(m.get("fair_value"))
    roe = _clean_float(m.get("roe"))
    roa = _clean_float(m.get("roa"))
    net_margin = _clean_float(m.get("net_margin"))
    revenue = _clean_float(m.get("revenue"))
    net_profit = _clean_float(m.get("net_profit"))
    debt_to_equity = _clean_float(m.get("debt_to_equity"))
    dividend_yield = _clean_float(m.get("dividend_yield"))

    sections: list[tuple[str, list[tuple[str, str, str, str]]]] = [
        (
            "1. Định giá",
            [
                ("P/E", fmt(pe, 2, style="multiple"), f"Tham chiếu ngành: {fmt(ind_pe, 1, style='multiple')}", _eval_pe(pe, ind_pe)),
                ("P/B", fmt(pb, 2, style="multiple"), "Giá / Giá trị sổ sách", _eval_pb(pb)),
                ("EPS", fmt(eps, style="vnd"), "Lợi nhuận trên mỗi cổ phiếu", _badge("Dương", "good") if (eps is not None and eps > 0) else (_badge("Âm", "bad") if eps is not None else _badge("—", "neutral"))),
                ("BVPS", fmt(bvps, style="vnd"), "Giá trị sổ sách mỗi cổ phiếu", _badge("Tham khảo", "neutral") if bvps is not None else _badge("—", "neutral")),
                ("Giá trị hợp lý (EPS×15)", fmt(fair_value, style="vnd"), "Ước tính nhanh theo Graham/Buffett", _eval_fair_value(current_price, fair_value)),
            ],
        ),
        (
            "2. Hiệu quả kinh doanh",
            [
                ("ROE", fmt(roe, 2, style="percent"), "Tỷ suất sinh lời trên VCSH", _eval_roe(roe)),
                ("ROA", fmt(roa, 2, style="percent"), "Tỷ suất sinh lời trên tổng tài sản", _badge("Hiệu quả", "good") if (roa is not None and roa >= 8) else _badge("Theo dõi", "neutral") if roa is not None else _badge("—", "neutral")),
                ("Biên lợi nhuận ròng", fmt(net_margin, 2, style="percent"), "Lợi nhuận sau thuế / Doanh thu", _eval_margin(net_margin)),
                ("Doanh thu", fmt(revenue, style="billion"), "Năm gần nhất", _badge("Quy mô", "neutral") if revenue is not None else _badge("—", "neutral")),
                ("Lợi nhuận sau thuế", fmt(net_profit, style="billion"), "Năm gần nhất", _badge("Có lãi", "good") if (net_profit is not None and net_profit > 0) else (_badge("Lỗ", "bad") if net_profit is not None else _badge("—", "neutral"))),
            ],
        ),
        (
            "3. An toàn tài chính & cổ tức",
            [
                ("Nợ / Vốn chủ sở hữu (D/E)", fmt(debt_to_equity, 2, style="multiple"), "Mức độ đòn bẩy tài chính", _eval_de(debt_to_equity)),
                ("Tỷ suất cổ tức", fmt(dividend_yield, 2, style="percent"), "Cổ tức / Giá cổ phiếu", _eval_div(dividend_yield)),
            ],
        ),
    ]

    rows_html: list[str] = []
    for group_title, items in sections:
        rows_html.append(
            f'<tr style="background:#1e293b;">'
            f'<td colspan="4" style="padding:10px 14px;font-weight:700;font-size:13px;'
            f'color:#93c5fd;letter-spacing:0.3px;border-top:1px solid #334155;">'
            f'{html.escape(group_title)}</td></tr>'
        )
        for label, value, note, badge in items:
            rows_html.append(
                f'<tr style="border-bottom:1px solid #1e293b;">'
                f'<td style="padding:10px 14px;color:#e2e8f0;font-weight:500;">{html.escape(label)}</td>'
                f'<td style="padding:10px 14px;color:#f8fafc;font-weight:700;text-align:right;font-variant-numeric:tabular-nums;">{html.escape(value)}</td>'
                f'<td style="padding:10px 14px;color:#94a3b8;font-size:12px;">{html.escape(note)}</td>'
                f'<td style="padding:10px 14px;text-align:right;">{badge}</td>'
                f'</tr>'
            )

    return (
        '<div style="border:1px solid #334155;border-radius:12px;overflow:hidden;background:#0f172a;">'
        '<table style="width:100%;border-collapse:collapse;font-family:Inter,system-ui,sans-serif;font-size:14px;">'
        '<thead>'
        '<tr style="background:#0b1220;color:#94a3b8;text-transform:uppercase;font-size:11px;letter-spacing:0.6px;">'
        '<th style="padding:10px 14px;text-align:left;">Chỉ số</th>'
        '<th style="padding:10px 14px;text-align:right;">Giá trị</th>'
        '<th style="padding:10px 14px;text-align:left;">Ghi chú</th>'
        '<th style="padding:10px 14px;text-align:right;">Đánh giá</th>'
        '</tr>'
        '</thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table>'
        '</div>'
    )
