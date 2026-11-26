import httpx
from app.config import Settings
from app.observability.logger import get_logger
from app.session.state import SessionState

logger = get_logger("lora.llm")


class HybridResponsePolisher:
    def __init__(self, settings: Settings) -> None:
        self.provider = settings.llm_provider.lower().strip()
        self.gemini_api_key = settings.gemini_api_key.strip()
        self.gemini_model = settings.gemini_model.strip()
        self.ollama_base_url = settings.ollama_base_url.rstrip("/")
        self.ollama_model = settings.ollama_model.strip()

    async def polish(self, session: SessionState, base_reply: str) -> tuple[str, bool]:
        """
        Retorna (texto_final, fallback_active).
        Nunca altera dados estruturados do draft; apenas humaniza a redação quando configurado.
        """
        if self.provider == "fallback":
            return base_reply, True

        prompt = (
            "Você é a Lora, assistente virtual pública de denúncias urbanas. "
            "Reescreva a resposta abaixo de forma acolhedora, clara e objetiva em português do Brasil, "
            "mantendo EXATAMENTE todos os dados factuais, categorias, prioridades, avisos e números de protocolo "
            "sem inventar nenhuma informação nova.\n\n"
            f"Estágio atual: {session.stage.value}\n"
            f"Resposta base: {base_reply}"
        )

        try:
            if self.provider == "gemini" and self.gemini_api_key:
                text = await self._call_gemini(prompt)
                return (text or base_reply), (text is None)
            if self.provider == "ollama":
                text = await self._call_ollama(prompt)
                return (text or base_reply), (text is None)
        except Exception as exc:
            logger.warning(
                "Falha no provedor LLM; acionando fallback determinístico",
                extra={"extra_data": {"provider": self.provider, "error": type(exc).__name__}},
            )

        return base_reply, True

    async def _call_gemini(self, prompt: str) -> str | None:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 350},
        }
        async with httpx.AsyncClient(timeout=3.5) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts and "text" in parts[0]:
                    return parts[0]["text"].strip()
        return None

    async def _call_ollama(self, prompt: str) -> str | None:
        url = f"{self.ollama_base_url}/api/generate"
        payload = {"model": self.ollama_model, "prompt": prompt, "stream": False}
        async with httpx.AsyncClient(timeout=3.5) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response", "").strip()
            return text or None
