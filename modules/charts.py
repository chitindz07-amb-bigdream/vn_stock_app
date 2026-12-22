"""Plotly chart builders (UI-framework independent, dark theme)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def _empty_figure(message: str = "Không có dữ liệu giá để hiển thị") -> go.Figure:
    """Trả về biểu đồ trống phong cách dark kèm thông báo thân thiện."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=15, color="#94a3b8"),
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        height=420,
        margin=dict(l=24, r=24, t=48, b=32),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def price_chart(df: pd.DataFrame | None, ticker: str, range_key: str = "1Y") -> go.Figure:
    """Vẽ biểu đồ đường giá đóng cửa theo phong cách dark (xanh nếu tăng, đỏ nếu giảm)."""
    sym = (ticker or "").strip().upper() or "—"
    period_label = (range_key or "1Y").strip().upper()

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _empty_figure(f"Không có dữ liệu giá cho mã {sym} ({period_label})")

    if "Date" not in df.columns or "Close" not in df.columns:
        return _empty_figure(f"Dữ liệu giá cho mã {sym} không hợp lệ")

    plot_df = df.copy()
    plot_df["Date"] = pd.to_datetime(plot_df["Date"], errors="coerce")
    plot_df["Close"] = pd.to_numeric(plot_df["Close"], errors="coerce")
    plot_df = plot_df.dropna(subset=["Date", "Close"]).sort_values("Date")

    if plot_df.empty:
        return _empty_figure(f"Không có phiên giao dịch hợp lệ cho mã {sym} ({period_label})")

    first_price = float(plot_df["Close"].iloc[0])
    last_price = float(plot_df["Close"].iloc[-1])
    is_up = last_price >= first_price

    line_color = "#22c55e" if is_up else "#ef4444"
    fill_color = "rgba(34, 197, 94, 0.14)" if is_up else "rgba(239, 68, 68, 0.14)"

    if first_price > 0:
        pct_change = ((last_price - first_price) / first_price) * 100.0
        delta_text = f"{pct_change:+.2f}%"
    else:
        delta_text = "—"

    custom_vol = (
        pd.to_numeric(plot_df["Volume"], errors="coerce").fillna(0)
        if "Volume" in plot_df.columns
        else pd.Series(0, index=plot_df.index)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Close"],
            mode="lines",
            name=sym,
            line=dict(color=line_color, width=2.4),
            fill="tozeroy",
            fillcolor=fill_color,
            customdata=custom_vol,
            hovertemplate=(
                "<b>%{x|%d/%m/%Y}</b><br>"
                "Giá đóng cửa: <b>%{y:,.0f} đ</b><br>"
                "Khối lượng: %{customdata:,.0f}<extra></extra>"
            ),
        )
    )

    # Đường tham chiếu giá đầu kỳ
    fig.add_hline(
        y=first_price,
        line_dash="dot",
        line_width=1,
        line_color="rgba(148, 163, 184, 0.45)",
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        height=440,
        hovermode="x unified",
        margin=dict(l=16, r=16, t=56, b=28),
        title=dict(
            text=(
                f"<b>{sym}</b> · {period_label} &nbsp;"
                f"<span style='color:{line_color};font-size:14px;'>{delta_text}</span>"
            ),
            x=0.01,
            y=0.95,
            font=dict(size=18, color="#f8fafc"),
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(51, 65, 85, 0.35)",
            linecolor="#334155",
            tickformat="%d/%m/%Y" if period_label in ("1W", "1M", "3M") else "%m/%Y",
        ),
        yaxis=dict(
            side="right",
            showgrid=True,
            gridcolor="rgba(51, 65, 85, 0.35)",
            tickformat=",.0f",
            ticksuffix=" đ",
            rangemode="normal",
        ),
        showlegend=False,
    )

    return fig
