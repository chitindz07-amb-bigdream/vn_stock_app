"""AI Chatbot module powered by Google Gemini API (google-genai SDK) in Warren Buffett style."""

from __future__ import annotations

import logging
from typing import Any

from modules.metrics import fmt

logger = logging.getLogger(__name__)

_MAX_TURNS = 10  # giữ tối đa 10 lượt hỏi-đáp (= 20 messages)
_PLACEHOLDER_PREFIXES = (
    "aiza_dan_key",
    "your_",
    "replace_",
    "sk-ant-",
)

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
    """Chatbot hỏi đáp báo cáo tài chính sử dụng Google Gemini SDK mới nhất (google-genai)."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "gemini-2.5-flash").strip()
        self.history: list[dict[str, str]] = []
        self._client: Any | None = None

        if self._has_valid_key():
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                logger.warning("Không thể khởi tạo Google Gemini client: %s", exc)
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
        """Gửi câu hỏi tới Google Gemini kèm bối cảnh tài chính của mã hiện tại."""
        question = (user_msg or "").strip()
        if not question:
            return "Bạn hãy nhập câu hỏi về doanh nghiệp hoặc báo cáo tài chính."

        if not self.is_ready():
            return (
                "⚠️ Chưa cấu hình `GEMINI_API_KEY` hợp lệ trong `.env` hoặc **Streamlit Secrets**. "
                "Vui lòng lấy key miễn phí tại https://aistudio.google.com/apikey rồi cấu hình lại."
            )

        try:
            from google.genai import errors, types
        except ImportError:
            return "⚠️ Thiếu thư viện `google-genai`. Hãy chạy `pip install -r requirements.txt`."

        system_prompt = _SYSTEM_PROMPT_BASE
        if stock_context and stock_context.strip():
            system_prompt = f"{_SYSTEM_PROMPT_BASE}\n\n--- DỮ LIỆU CỔ PHIẾU ---\n{stock_context.strip()}"

        pending_messages = self.history + [{"role": "user", "content": question}]
        max_messages = _MAX_TURNS * 2
        if len(pending_messages) > max_messages:
            pending_messages = pending_messages[-max_messages:]
            # Đảm bảo lượt đầu tiên trong lịch sử luôn là 'user'
            while pending_messages and pending_messages[0].get("role") != "user":
                pending_messages.pop(0)

        contents = [
            types.Content(
                role="model" if msg["role"] in ("assistant", "model") else "user",
                parts=[types.Part(text=msg["content"])],
            )
            for msg in pending_messages
        ]

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.4,
                    max_output_tokens=2048,
                ),
            )

            answer = (getattr(response, "text", None) or "").strip()
            if not answer:
                return "AI chưa trả về nội dung. Bạn thử đặt câu hỏi cụ thể hơn nhé."

            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "model", "content": answer})
            self._trim_history()
            return answer

        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            logger.warning("Lỗi Google Gemini API (code=%s): %s", code, exc)
            if code in (400, 401, 403):
                return (
                    "⚠️ `GEMINI_API_KEY` không hợp lệ hoặc chưa được cấp quyền. "
                    "Vui lòng kiểm tra lại key trong **Streamlit Secrets** hoặc file `.env`."
                )
            if code == 429:
                return (
                    "⚠️ Đã chạm giới hạn lượt hỏi miễn phí (rate limit) của Gemini API. "
                    "Vui lòng đợi khoảng 1 phút rồi hỏi lại."
                )
            return f"⚠️ Lỗi kết nối tới Google Gemini API (mã {code}): {getattr(exc, 'message', exc)}."
        except Exception as exc:
            logger.exception("Lỗi không mong đợi trong ChatBot.ask: %s", exc)
            return "⚠️ Đã xảy ra lỗi tạm thời khi gọi Gemini AI. Vui lòng thử lại."
