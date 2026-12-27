from ohara.llm.base import LLM, IncompleteAnswer


class AnthropicLLM(LLM):
    def __init__(self, api_key: str, model: str = "claude-haiku-4-5-20251001"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        if self.strict and message.stop_reason != "end_turn":
            raise IncompleteAnswer(f"{self.model}: stopped early ({message.stop_reason})")
        return message.content[0].text
