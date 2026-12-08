from __future__ import annotations

import httpx


class OllamaLLM:
    def __init__(self, model: str, base_url: str) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    def complete(self, system: str, user: str, *, max_tokens: int | None = None) -> str:
        user_text = user if user.rstrip().endswith("/no_think") else f"{user}\n/no_think"
        options: dict = {"temperature": 0.1}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        with httpx.Client(timeout=600.0) as client:
            # Prefer /api/chat; fall back to /api/generate for generate-only models (e.g. tev1).
            chat_payload = {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
                "stream": False,
                "options": options,
            }
            response = client.post(f"{self._base_url}/api/chat", json=chat_payload)
            if response.status_code == 400 and "does not support chat" in response.text:
                prompt = f"System:\n{system}\n\nUser:\n{user_text}\n\nAssistant:"
                gen_payload = {
                    "model": self._model,
                    "prompt": prompt,
                    "stream": False,
                    "options": options,
                }
                response = client.post(f"{self._base_url}/api/generate", json=gen_payload)
                response.raise_for_status()
                data = response.json()
                return str(data.get("response") or "").strip()

            if response.is_error:
                detail = response.text[:300]
                raise httpx.HTTPStatusError(
                    f"Ollama {response.status_code} for model={self._model!r}: {detail}. "
                    f"Set LLM_MODEL to a chat-capable tag (e.g. granite4.2:8b, qwen-hf).",
                    request=response.request,
                    response=response,
                )
            data = response.json()

        message = data.get("message", {})
        content = str(message.get("content") or "").strip()
        if not content:
            content = str(message.get("thinking") or "").strip()
        return content
