"""
Model specs for evals: "<provider>:<model>".

    ollama:llama3.2:3b                      local Ollama (OHARA_OLLAMA_BASE_URL)
    openrouter:anthropic/claude-opus-5.5    OpenRouter, needs OPENROUTER_API_KEY
    openai:gpt-6-luna                       OpenAI, needs OHARA_OPENAI_API_KEY or OPENAI_API_KEY
    compat:<model>@<base_url>               any other OpenAI-compatible server (vLLM, LM Studio)

Cloud models are for measurement only. The server's default stays local.
"""
import os

from ohara.llm.base import LLM

OPENROUTER_URL = "https://openrouter.ai/api/v1"
CLOUD_PROVIDERS = {"openrouter", "openai"}


def parse_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"bad model spec {spec!r}; expected <provider>:<model>")
    return provider, model


def is_local(spec: str) -> bool:
    return parse_spec(spec)[0] in ("ollama", "compat")


def build_eval_llm(spec: str) -> LLM:
    """
    The model named by spec, set up for measuring: cut-off answers raise instead of being
    graded, and temperature is 0 so runs repeat as closely as the provider allows. `openai:`
    gets no temperature because its reasoning models reject the field.
    """
    llm = _build(spec)
    llm.strict = True
    return llm


def _build(spec: str) -> LLM:
    from ohara.llm.openai import OpenAILLM

    provider, model = parse_spec(spec)
    if provider == "ollama":
        from ohara.llm.ollama import OllamaLLM
        return OllamaLLM(model=model, base_url=os.getenv("OHARA_OLLAMA_BASE_URL", "http://localhost:11434"),
                         timeout=600.0, options={"temperature": 0, "seed": 0})
    if provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set (put it in .env)")
        return OpenAILLM(api_key=key, model=model, base_url=OPENROUTER_URL,
                         options={"temperature": 0})
    if provider == "openai":
        key = os.getenv("OHARA_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise SystemExit("OHARA_OPENAI_API_KEY / OPENAI_API_KEY is not set")
        return OpenAILLM(api_key=key, model=model)
    if provider == "compat":
        name, at, base = model.rpartition("@")
        if not at:
            raise ValueError("compat spec needs <model>@<base_url>")
        return OpenAILLM(api_key=os.getenv("OHARA_OPENAI_API_KEY", ""), model=name, base_url=base,
                         options={"temperature": 0})
    raise ValueError(f"unknown provider {provider!r} in {spec!r}")
