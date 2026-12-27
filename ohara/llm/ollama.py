import httpx
from ohara.llm.base import LLM, IncompleteAnswer


class OllamaLLM(LLM):
    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434",
                 timeout: float = 120.0, options: dict | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.options = options or {}   # Ollama model options, e.g. {"temperature": 0}

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    **({"options": self.options} if self.options else {}),
                },
            )
            response.raise_for_status()
            data = response.json()
            if self.strict and data.get("done_reason") == "length":
                raise IncompleteAnswer(f"{self.model}: answer cut off at the length limit")
            return data["message"]["content"]
