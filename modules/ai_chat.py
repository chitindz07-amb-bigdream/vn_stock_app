"""AI Chatbot module powered by Anthropic Claude in Warren Buffett value-investing style."""

from __future__ import annotations

import logging
from typing import Any

from modules.metrics import fmt

logger = logging.getLogger(__name__)

_MAX_TURNS = 10  # giữ tối đa 10 lượt hỏi-đáp (= 20 messages)
_PLACEHOLDER_PREFIXES = ("sk-ant-dan_key", "sk-ant-your", "your_", "replace_")

_SYSTEM_PROMPT_BASE = (
    "Bạn là chuyên gia phân tích chứng khoán Việt Nam theo triết lý đầu tư giá trị "
    "của Warren Buffett và Benjamin Graham (tập trung vào lợi thế cạnh tranh bền vững, "
    "ROE cao ổn định, biên lợi nhuận dày, nợ vay thấp, biên an toàn khi định giá). "
    "Hãy trả lời ngắn gọn, sắc bén, bằng tiếng Việt dễ hiểu, dẫn chứng trực tiếp từ số liệu "
    "được cung cấp. Nếu một chỉ số bị thiếu ('—'), hãy nói rõ là thiếu dữ liệu thay vì bịa số. "
    "LUÔN kết thúc câu trả lời bằng một lưu ý ngắn gọn: "
    "'Lưu ý: Nội dung chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.'"
)


def build_stock_context(ticker: str, metrics: dict[str, Any] | None) -> str:
    """Tạo đoạn tóm tắt các chỉ số tài chính để đưa vào system prompt."""
    m = metrics if isinstance(metrics, dict) else {}
    sym = (ticker or m.get("ticker") or "N/A").strip().upper()
    industry = m.get("industry") or "Không rõ"

    lines = [
        f"Mã cổ phiếu đang phân tích: {sym}",
        f"Ngành: {industry}",
        f"Giá hiện tại: {fmt(m.get('current_price'), style='vnd')}",
        f"Giá trị hợp lý tham khảo (EPS × 15): {fmt(m.get('fair_value'), style='vnd')}",
        f"P/E: {fmt(m.get('pe'), 2, style='multiple')} (P/E tham chiếu ngành: {fmt(m.get('industry_pe'), 1, style='multiple')})",
        f"P/B: {fmt(m.get('pb'), 2, style='multiple')}",
        f"EPS: {fmt(m.get('eps'), style='vnd')}",
        f"BVPS: {fmt(m.get('bvps'), style='vnd')}",
        f"ROE: {fmt(m.get('roe'), 2, style='percent')}",
        f"ROA: {fmt(m.get('roa'), 2, style='percent')}",
        f"Biên lợi nhuận ròng: {fmt(m.get('net_margin'), 2, style='percent')}",
        f"Doanh thu năm gần nhất: {fmt(m.get('revenue'), style='billion')}",
        f"Lợi nhuận sau thuế năm gần nhất: {fmt(m.get('net_profit'), style='billion')}",
        f"Nợ / Vốn chủ sở hữu (D/E): {fmt(m.get('debt_to_equity'), 2, style='multiple')}",
        f"Tỷ suất cổ tức: {fmt(m.get('dividend_yield'), 2, style='percent')}",
    ]
    return "\n".join(lines)


class ChatBot:
    """Chatbot hỏi đáp báo cáo tài chính sử dụng Anthropic SDK."""

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "claude-sonnet-4-20250514").strip()
        self.history: list[dict[str, str]] = []
        self._client: Any | None = None

        if self._has_valid_key():
            try:
                import anthropic

                self._client = anthropic.Anthropic(api_key=self.api_key)
            except Exception as exc:
                logger.warning("Không thể khởi tạo Anthropic client: %s", exc)
                self._client = None

    def _has_valid_key(self) -> bool:
        if not self.api_key:
            return False
        low = self.api_key.lower()
        return not any(low.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)

    def is_ready(self) -> bool:
        """Kiểm tra chatbot đã có API key hợp lệ và client sẵn sàng chưa."""
        return self._client is not None and self._has_valid_key()

    def reset(self) -> None:
        """Xóa lịch sử hội thoại."""
        self.history.clear()

    def _trim_history(self) -> None:
        """Giữ tối đa 10 lượt hội thoại gần nhất (20 tin nhắn)."""
        max_messages = _MAX_TURNS * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def ask(self, user_msg: str, stock_context: str = "") -> str:
        """Gửi câu hỏi tới Claude kèm bối cảnh tài chính của mã hiện tại."""
        question = (user_msg or "").strip()
        if not question:
            return "Bạn hãy nhập câu hỏi về doanh nghiệp hoặc báo cáo tài chính."

        if not self.is_ready():
            return (
                "⚠️ Chưa cấu hình `ANTHROPIC_API_KEY` hợp lệ trong file `.env`. "
                "Vui lòng dán API key thật của Anthropic rồi khởi động lại ứng dụng."
            )

        system_prompt = _SYSTEM_PROMPT_BASE
        if stock_context and stock_context.strip():
            system_prompt = f"{_SYSTEM_PROMPT_BASE}\n\n--- DỮ LIỆU CỔ PHIẾU ---\n{stock_context.strip()}"

        pending_messages = self.history + [{"role": "user", "content": question}]
        max_messages = _MAX_TURNS * 2
        if len(pending_messages) > max_messages:
            pending_messages = pending_messages[-max_messages:]
            # Anthropic API yêu cầu tin nhắn đầu tiên phải có role='user'
            while pending_messages and pending_messages[0].get("role") != "user":
                pending_messages.pop(0)

        try:
            import anthropic
        except ImportError:
            return "⚠️ Thiếu thư viện `anthropic`. Hãy chạy `pip install -r requirements.txt`."

        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=pending_messages,
            )

            parts: list[str] = []
            for block in getattr(response, "content", []) or []:
                text = getattr(block, "text", None)
                if text:
                    parts.append(text)
            answer = "\n".join(parts).strip()
            if not answer:
                return "AI chưa trả về nội dung. Bạn thử đặt câu hỏi cụ thể hơn nhé."

            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            self._trim_history()
            return answer

        except anthropic.AuthenticationError:
            return "⚠️ API key Anthropic không hợp lệ hoặc đã hết hiệu lực. Vui lòng kiểm tra lại file `.env`."
        except anthropic.RateLimitError:
            return "⚠️ Đã chạm giới hạn tốc độ (rate limit) của Anthropic API. Vui lòng thử lại sau ít phút."
        except anthropic.APIError as exc:
            logger.warning("Lỗi Anthropic API: %s", exc)
            return f"⚠️ Lỗi kết nối tới Claude API: {exc}. Vui lòng thử lại sau."
        except Exception as exc:
            logger.exception("Lỗi không mong đợi trong ChatBot.ask: %s", exc)
            return "⚠️ Đã xảy ra lỗi tạm thời khi gọi AI. Vui lòng thử lại."
