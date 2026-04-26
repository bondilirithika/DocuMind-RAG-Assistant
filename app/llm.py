import httpx
from openai import OpenAI

from app.config import settings


SYSTEM_PROMPT = (
    "You are a helpful AI knowledge assistant. "
    "Use only the retrieved context when possible. "
    "If the context is insufficient, say what is missing clearly."
)


class LLMClient:
    def __init__(self) -> None:
        self.provider = settings.llm_provider.lower().strip()
        self.client: OpenAI | None = None

        if self.provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")
            self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        elif self.provider == "gemini":
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        elif self.provider == "ollama":
            if not settings.ollama_base_url:
                raise ValueError("OLLAMA_BASE_URL is missing. Add it to your .env file.")
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use openai, gemini, or ollama."
            )

    def answer(self, query: str, context_chunks: list[str]) -> str:
        context_block = "\n\n".join(
            [f"[Chunk {idx + 1}]\n{chunk}" for idx, chunk in enumerate(context_chunks)]
        )

        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Retrieved Context:\n{context_block}\n\n"
            "Return a concise answer with key details."
        )

        if self.provider == "openai":
            return self._answer_openai(user_prompt)
        if self.provider == "gemini":
            return self._answer_gemini(user_prompt)
        return self._answer_ollama(user_prompt)

    def _answer_openai(self, user_prompt: str) -> str:
        if self.client is None:
            raise RuntimeError("OpenAI client was not initialized.")

        response = self.client.chat.completions.create(
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or "No response generated."

    def _answer_gemini(self, user_prompt: str) -> str:
        url = (
            f"{settings.gemini_base_url}/models/{settings.gemini_model}:generateContent"
            f"?key={settings.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"}]}],
            "generationConfig": {"temperature": settings.llm_temperature},
        }

        response = httpx.post(url, json=payload, timeout=60.0)
        response.raise_for_status()
        data = response.json()

        candidates = data.get("candidates", [])
        if not candidates:
            return "No response generated."

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)
        return text or "No response generated."

    def _answer_ollama(self, user_prompt: str) -> str:
        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
        headers = {"Content-Type": "application/json"}
        if settings.ollama_api_key:
            headers["Authorization"] = f"Bearer {settings.ollama_api_key}"

        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": settings.llm_temperature},
        }

        response = httpx.post(url, json=payload, headers=headers, timeout=90.0)
        response.raise_for_status()
        data = response.json()

        message = data.get("message", {})
        text = message.get("content", "")
        return text or "No response generated."
