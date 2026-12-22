"""Streamlit Web App: Phân tích cổ phiếu Việt Nam theo phong cách đầu tư giá trị (Buffett)."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from config import (
    DATA_SOURCE,
    DEFAULT_TICKERS,
    FALLBACK_SOURCES,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    PAGE_CONFIG,
    get_gemini_api_key,
)
from modules.ai_chat import ChatBot, build_stock_context
from modules.charts import price_chart
from modules.data_loader import (
    get_financial_summary,
    get_last_errors,
    get_stock_history,
    get_vnstock_version,
)
from modules.metrics import compute_metrics, fmt, metrics_table_html

st.set_page_config(**PAGE_CONFIG)

# -------------------- DARK MODE CSS --------------------
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #172554 0%, #0b1220 40%, #070b14 100%);
            color: #e2e8f0;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            color: #f8fafc;
            letter-spacing: -0.02em;
            margin-bottom: 0.2rem;
        }
        .hero-sub {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-bottom: 1.2rem;
        }
        .kpi-card {
            background: linear-gradient(145deg, #0f172a 0%, #131f37 100%);
            border: 1px solid #26354d;
            border-radius: 14px;
            padding: 16px 18px;
            height: 100%;
        }
        .kpi-label {
            color: #94a3b8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .kpi-value {
            color: #f8fafc;
            font-size: 1.55rem;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.85rem;
            font-weight: 600;
            margin-top: 6px;
        }
        .buffett-box {
            background: #0f172a;
            border: 1px solid #26354d;
            border-left: 4px solid #3b82f6;
            border-radius: 10px;
            padding: 12px 16px;
            margin-top: 14px;
            color: #cbd5e1;
            font-size: 0.9rem;
        }
        .ticker-badge {
            display: inline-block;
            background: rgba(59, 130, 246, 0.16);
            color: #93c5fd;
            border: 1px solid rgba(59, 130, 246, 0.35);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            margin-right: 8px;
        }
        .disclaimer {
            color: #64748b;
            font-size: 0.78rem;
            margin-top: 1.6rem;
            text-align: center;
        }
        div[data-testid="stButton"] > button {
            border-radius: 999px;
            border: 1px solid #334155;
            background: #0f172a;
            color: #cbd5e1;
            font-weight: 600;
            padding: 0.25rem 0.75rem;
        }
        div[data-testid="stButton"] > button:hover {
            border-color: #60a5fa;
            color: #f8fafc;
            background: #1e293b;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #1e293b;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            color: #94a3b8;
            font-weight: 600;
            padding: 10px 18px;
        }
        .stTabs [aria-selected="true"] {
            color: #f8fafc !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- SESSION STATE INIT --------------------
if "selected_ticker" not in st.session_state:
    st.session_state["selected_ticker"] = "VNM"
if "ticker_input" not in st.session_state:
    st.session_state["ticker_input"] = "VNM"
if "active_ticker" not in st.session_state:
    st.session_state["active_ticker"] = "VNM"
if "chart_range" not in st.session_state:
    st.session_state["chart_range"] = "1Y"
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "chatbot" not in st.session_state:
    st.session_state["chatbot"] = ChatBot(api_key=GEMINI_API_KEY or get_gemini_api_key(), model=GEMINI_MODEL)
elif not st.session_state["chatbot"].is_ready():
    # Tự nạp lại nếu người dùng vừa thêm GEMINI_API_KEY vào Streamlit Secrets
    latest_key = get_gemini_api_key()
    if latest_key:
        st.session_state["chatbot"] = ChatBot(api_key=latest_key, model=GEMINI_MODEL)


def _select_ticker(symbol: str) -> None:
    """Callback khi bấm chip mã gợi ý."""
    sym = symbol.strip().upper()
    st.session_state["selected_ticker"] = sym
    st.session_state["ticker_input"] = sym


def _on_search_change() -> None:
    """Callback khi người dùng nhập mã mới vào ô tìm kiếm."""
    raw = (st.session_state.get("ticker_input") or "").strip().upper()
    st.session_state["selected_ticker"] = raw


# -------------------- HEADER & SEARCH --------------------
st.markdown('<div class="hero-title">📈 Phân tích cổ phiếu Việt Nam</div>', unsafe_allow_html=True)
_SOURCES_LABEL = " → ".join(FALLBACK_SOURCES)
st.markdown(
    f'<div class="hero-sub">Phong cách đầu tư giá trị Warren Buffett · '
    f'Dữ liệu {html.escape(_SOURCES_LABEL)} (vnstock) · Trợ lý AI Google Gemini</div>',
    unsafe_allow_html=True,
)

search_col, hint_col = st.columns([1.4, 2.6], vertical_alignment="bottom")
with search_col:
    st.text_input(
        "Nhập mã cổ phiếu (VD: VNM, FPT, HPG)",
        key="ticker_input",
        max_chars=10,
        placeholder="Nhập mã cổ phiếu...",
        on_change=_on_search_change,
    )

with hint_col:
    st.caption("Mã gợi ý nhanh")
    chip_cols = st.columns(len(DEFAULT_TICKERS))
    for col, sym in zip(chip_cols, DEFAULT_TICKERS):
        with col:
            st.button(
                sym,
                key=f"chip_{sym}",
                use_container_width=True,
                on_click=_select_ticker,
                args=(sym,),
            )

ticker = (st.session_state.get("selected_ticker") or "").strip().upper()

# Reset lịch sử AI khi người dùng đổi sang mã cổ phiếu khác
if st.session_state.get("active_ticker") != ticker:
    st.session_state["active_ticker"] = ticker
    st.session_state["chat_messages"] = []
    chatbot_obj: ChatBot = st.session_state["chatbot"]
    chatbot_obj.reset()

# Kiểm tra mã hợp lệ
if not ticker:
    st.info("Hãy nhập một mã cổ phiếu Việt Nam (ví dụ: **VNM**, **HPG**, **FPT**) để bắt đầu phân tích.")
    st.stop()

if not re.match(r"^[A-Z0-9]{2,10}$", ticker):
    st.error(f"❌ Mã cổ phiếu **`{ticker}`** không hợp lệ. Chỉ nhập chữ cái và số (2–10 ký tự), ví dụ: `VNM`, `FPT`.")
    st.stop()

# -------------------- LOAD DATA --------------------
chart_range_options = ["1W", "1M", "3M", "6M", "1Y", "2Y", "5Y", "MAX"]
active_range = st.session_state.get("chart_range", "1Y")
if active_range not in chart_range_options:
    active_range = "1Y"

top_level_exceptions: list[Exception] = []
with st.spinner(f"Đang tải dữ liệu {ticker} (ưu tiên {DATA_SOURCE})..."):
    try:
        price_df = get_stock_history(ticker, active_range)
    except Exception as exc:
        top_level_exceptions.append(exc)
        price_df = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    try:
        fin_summary = get_financial_summary(ticker)
    except Exception as exc:
        top_level_exceptions.append(exc)
        fin_summary = {"ticker": ticker}

metrics = compute_metrics(ticker, price_df, fin_summary)
loader_errors = get_last_errors(ticker)

# Xác định trường hợp mã không tồn tại / API lỗi / dữ liệu rỗng
has_price = isinstance(price_df, pd.DataFrame) and not price_df.empty
numeric_fin_keys = ("pe", "pb", "roe", "roa", "eps", "bvps", "revenue", "net_profit", "debt_to_equity", "dividend_yield")
has_fin = any(metrics.get(k) is not None for k in numeric_fin_keys)


def _render_debug_errors(expanded: bool = False) -> None:
    if not loader_errors and not top_level_exceptions:
        return
    with st.expander("🔍 Chi tiết lỗi kỹ thuật (debug)", expanded=expanded):
        st.caption(f"Phiên bản `vnstock`: **`{get_vnstock_version()}`** · Thứ tự nguồn: `{_SOURCES_LABEL}`")
        if loader_errors:
            st.code("\n".join(loader_errors), language="text")
        for exc in top_level_exceptions:
            st.exception(exc)


if not has_price and not has_fin:
    st.error(
        f"❌ Không tìm thấy dữ liệu cho mã **`{ticker}`** qua các nguồn `{_SOURCES_LABEL}` "
        f"(mã không tồn tại, máy chủ nước ngoài bị chặn, API `vnstock` đổi chuẩn hoặc chạm giới hạn truy cập)."
    )
    _render_debug_errors(expanded=True)
    st.stop()

if not has_price:
    st.warning(f"⚠️ Tạm thời chưa lấy được dữ liệu giá của **`{ticker}`**. Các chỉ số tài chính vẫn được hiển thị bên dưới.")
    _render_debug_errors(expanded=False)
elif not has_fin:
    st.warning(f"⚠️ Tạm thời chưa lấy được đầy đủ báo cáo tài chính của **`{ticker}`**. Biểu đồ giá vẫn sẵn sàng.")
    _render_debug_errors(expanded=False)

# -------------------- HEADER KPI ROW --------------------
industry_label = html.escape(str(metrics.get("industry") or "Chưa rõ ngành"))
st.markdown(
    f'<div style="margin: 14px 0 12px 0;">'
    f'<span class="ticker-badge">{html.escape(ticker)}</span>'
    f'<span style="color:#cbd5e1;font-size:0.92rem;font-weight:500;">{industry_label}</span>'
    f'</div>',
    unsafe_allow_html=True,
)

current_price = metrics.get("current_price")
fair_value = metrics.get("fair_value")

# Tính % thay đổi giá trong kỳ hiện tại
period_change_html = '<span style="color:#94a3b8;">Chưa có biến động kỳ</span>'
if has_price and "Close" in price_df.columns and len(price_df) >= 2:
    closes = pd.to_numeric(price_df["Close"], errors="coerce").dropna()
    if len(closes) >= 2 and float(closes.iloc[0]) > 0:
        chg_pct = ((float(closes.iloc[-1]) - float(closes.iloc[0])) / float(closes.iloc[0])) * 100.0
        chg_color = "#4ade80" if chg_pct >= 0 else "#f87171"
        arrow = "▲" if chg_pct >= 0 else "▼"
        period_change_html = f'<span style="color:{chg_color};">{arrow} {chg_pct:+.2f}% ({html.escape(active_range)})</span>'

# So sánh Fair Value (EPS * 15) với giá hiện tại
fv_sub_html = '<span style="color:#94a3b8;">Thiếu EPS dương để định giá</span>'
fv_color = "#f8fafc"
if fair_value is not None and current_price is not None and current_price > 0:
    upside = ((fair_value - current_price) / current_price) * 100.0
    if fair_value >= current_price:
        fv_color = "#4ade80"
        fv_sub_html = f'<span style="color:#4ade80;">▲ Thấp hơn giá trị hợp lý {upside:+.1f}%</span>'
    else:
        fv_color = "#f87171"
        fv_sub_html = f'<span style="color:#f87171;">▼ Cao hơn giá trị hợp lý {upside:+.1f}%</span>'
elif fair_value is not None:
    fv_sub_html = '<span style="color:#94a3b8;">EPS × 15 (chưa có giá hiện tại)</span>'

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Giá hiện tại</div>'
        f'<div class="kpi-value">{html.escape(fmt(current_price, style="vnd"))}</div>'
        f'<div class="kpi-sub">{period_change_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">Giá trị hợp lý (EPS×15)</div>'
        f'<div class="kpi-value" style="color:{fv_color};">{html.escape(fmt(fair_value, style="vnd"))}</div>'
        f'<div class="kpi-sub">{fv_sub_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with k3:
    pe_val = metrics.get("pe")
    ind_pe_val = metrics.get("industry_pe")
    pe_note = f"Ngành: {fmt(ind_pe_val, 1, style='multiple')}" if ind_pe_val is not None else "—"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">P/E · P/B</div>'
        f'<div class="kpi-value">{html.escape(fmt(pe_val, 2, style="multiple"))}</div>'
        f'<div class="kpi-sub" style="color:#94a3b8;">P/B: {html.escape(fmt(metrics.get("pb"), 2, style="multiple"))} · {html.escape(pe_note)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
with k4:
    roe_val = metrics.get("roe")
    de_val = metrics.get("debt_to_equity")
    roe_color = "#4ade80" if (roe_val is not None and roe_val >= 15.0) else "#f8fafc"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">ROE · D/E</div>'
        f'<div class="kpi-value" style="color:{roe_color};">{html.escape(fmt(roe_val, 2, style="percent"))}</div>'
        f'<div class="kpi-sub" style="color:#94a3b8;">Nợ/VCSH: {html.escape(fmt(de_val, 2, style="multiple"))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.write("")

# -------------------- 3 TABS --------------------
tab_metrics, tab_chart, tab_ai = st.tabs(["📊 Chỉ số", "📈 Biểu đồ", "🤖 Hỏi AI"])

with tab_metrics:
    st.markdown(metrics_table_html(metrics), unsafe_allow_html=True)

    # Ghi chú nhanh theo tiêu chí Buffett
    checks: list[str] = []
    if metrics.get("roe") is not None:
        checks.append(
            f"{'✅' if metrics['roe'] >= 15 else '⚠️'} ROE {fmt(metrics['roe'], 2, style='percent')} "
            f"(Buffett ưu tiên ≥ 15%)"
        )
    if metrics.get("debt_to_equity") is not None:
        checks.append(
            f"{'✅' if metrics['debt_to_equity'] <= 0.5 else '⚠️'} D/E {fmt(metrics['debt_to_equity'], 2, style='multiple')} "
            f"(nợ thấp giúp an toàn trong suy thoái)"
        )
    if metrics.get("net_margin") is not None:
        checks.append(
            f"{'✅' if metrics['net_margin'] >= 10 else '⚠️'} Biên ròng {fmt(metrics['net_margin'], 2, style='percent')}"
        )
    if fair_value is not None and current_price is not None and current_price > 0:
        margin_safety = ((fair_value - current_price) / fair_value) * 100.0 if fair_value > 0 else 0.0
        checks.append(
            f"{'✅' if current_price <= fair_value else '⚠️'} Biên an toàn ước tính: {margin_safety:+.1f}%"
        )

    if checks:
        st.markdown(
            '<div class="buffett-box"><b>Góc nhìn nhanh kiểu Buffett:</b><br>'
            + " &nbsp;|&nbsp; ".join(html.escape(c) for c in checks)
            + "</div>",
            unsafe_allow_html=True,
        )

with tab_chart:
    if hasattr(st, "segmented_control"):
        chosen_range = st.segmented_control(
            "Khoảng thời gian",
            options=chart_range_options,
            default=active_range,
            key="range_selector",
            label_visibility="collapsed",
        )
    else:
        chosen_range = st.radio(
            "Khoảng thời gian",
            options=chart_range_options,
            index=chart_range_options.index(active_range),
            horizontal=True,
            key="range_selector",
            label_visibility="collapsed",
        )

    # Nếu người dùng chọn kỳ mới -> đồng bộ cả KPI header và biểu đồ (đã có cache nên không gọi trùng API)
    if chosen_range and chosen_range != active_range:
        st.session_state["chart_range"] = chosen_range
        st.rerun()

    fig = price_chart(price_df, ticker, active_range)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with tab_ai:
    chatbot: ChatBot = st.session_state["chatbot"]
    stock_context = build_stock_context(ticker, metrics)

    top_ai_col, btn_ai_col = st.columns([4, 1])
    with top_ai_col:
        st.caption(f"Đang hỏi AI về **{ticker}** · Tối đa 10 lượt hội thoại gần nhất")
    with btn_ai_col:
        if st.button("🗑️ Xóa lịch sử", key="clear_chat_btn", use_container_width=True):
            chatbot.reset()
            st.session_state["chat_messages"] = []
            st.rerun()

    if not chatbot.is_ready():
        st.warning(
            "⚠️ **Chưa phát hiện `GEMINI_API_KEY` hợp lệ** trong **Streamlit Secrets** hoặc file `.env`. "
            "Các tab **Chỉ số** và **Biểu đồ** vẫn hoạt động bình thường. "
            "Hãy lấy key miễn phí tại [aistudio.google.com/apikey](https://aistudio.google.com/apikey) "
            "rồi dán vào `GEMINI_API_KEY` để bật chatbot AI."
        )

    # Hiển thị lịch sử chat
    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            st.markdown(
                f"Chào bạn! Tôi là trợ lý đầu tư giá trị theo phong cách Warren Buffett. "
                f"Bạn có thể hỏi bất kỳ điều gì về **{ticker}**, ví dụ:\n"
                f"- *ROE {ticker} tốt không?*\n"
                f"- *Định giá hiện tại so với giá trị hợp lý ra sao?*\n"
                f"- *Mức nợ vay D/E của {ticker} có an toàn không?*"
            )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        f"Hỏi về báo cáo tài chính {ticker}...",
        disabled=not chatbot.is_ready(),
        key="ai_chat_input",
    )

    if user_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("AI đang phân tích..."):
                reply = chatbot.ask(user_prompt, stock_context=stock_context)
            st.markdown(reply)

        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
        # Cắt đồng bộ giao diện hiển thị 10 lượt gần nhất
        if len(st.session_state["chat_messages"]) > 20:
            st.session_state["chat_messages"] = st.session_state["chat_messages"][-20:]

st.markdown(
    f'<div class="disclaimer">Dữ liệu lấy từ nguồn {html.escape(_SOURCES_LABEL)} thông qua vnstock (cache 1 giờ). '
    'Thông tin và phân tích AI chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.</div>',
    unsafe_allow_html=True,
)
