from abc import ABC, abstractmethod


class IncompleteAnswer(RuntimeError):
    """The model stopped before finishing (length limit, content filter)."""


class LLM(ABC):
    strict = False   # True: raise IncompleteAnswer instead of returning a cut-off answer (evals)


    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...
