import httpx

from ohara.llm.base import LLM, IncompleteAnswer

OPENAI_BASE_URL = "https://api.openai.com/v1"


class OpenAILLM(LLM):
    """
    Any OpenAI-compatible chat-completions endpoint: OpenAI itself, OpenRouter, vLLM,
    LM Studio, llama.cpp server, Ollama's /v1. Plain HTTP, so no SDK dependency.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gpt-4o-mini",
        base_url: str = OPENAI_BASE_URL,
        timeout: float = 180.0,
        max_retries: int = 3,
        options: dict | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or OPENAI_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.options = options or {}   # extra request fields, e.g. {"temperature": 0}
        self.last_usage: dict | None = None

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **self.options,
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    r = client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                data = r.json()
                self.last_usage = data.get("usage")
                if not data.get("choices") or data["choices"][0].get("error"):
                    # OpenRouter reports some upstream failures inside a 200 response
                    raise httpx.TransportError(f"no answer in response: {str(data)[:200]}")
                choice = data["choices"][0]
                reason = choice.get("finish_reason")
                if self.strict and reason in ("length", "content_filter", "error"):
                    raise IncompleteAnswer(f"{self.model}: stopped early ({reason})")
                return choice["message"]["content"] or ""
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last_error = e
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 429:
                    raise
                import time
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{self.model}: request failed after {self.max_retries} attempts") from last_error
