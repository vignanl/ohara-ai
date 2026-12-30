import re
from pathlib import PurePath
from typing import List
from ohara.models import RankedChunk, Message


# Words that say nothing about which document is meant.
_COMMON_WORDS = frozenset(
    "a an and any are as at be by can did do does for from had has have how i in is it its many "
    "much my of on or our the their this that to was were what when where which who whose will "
    "with".split()
)


def _file_name(chunk: RankedChunk) -> str:
    # File name only: a full path would tell a cloud LLM the user's name and folders
    return PurePath(chunk.chunk.metadata.get("source_path") or "unknown").name


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", re.sub(r"['\u2019]s\b", "", text.lower())))


def fits_several_documents(question: str, chunks: List[RankedChunk]) -> bool:
    """
    True when nothing in the question says which of the documents is meant: every telling
    word in it is found in all of them, or in none. "What is the current meter reading?"
    fits two electricity bills; "Arjun's meter reading" fits only one.
    """
    documents: dict[str, set[str]] = {}
    for c in chunks:
        name = _file_name(c)
        documents.setdefault(name, _words(name)).update(_words(c.chunk.text))
    if len(documents) < 2:
        return False
    found_in = [sum(w in words for words in documents.values())
                for w in _words(question) - _COMMON_WORDS]
    return any(found_in) and all(n in (0, len(documents)) for n in found_in)


class PromptBuilder:
    def build_system_prompt(self) -> str:
        return (
            "You are Ohara, a helpful assistant with access to the user's personal documents. "
            "For greetings, casual conversation, or general questions that don't need document lookup, "
            "respond naturally and helpfully. "
            "When the user's question relates to their documents and relevant context is provided, "
            "base your answer on that context and mention the source document. "
            "If a document-related question cannot be answered from the provided context, say: "
            "'I could not find this in your documents.' "
            "Never fabricate information from documents."
        )

    def _context_block(self, chunks: List[RankedChunk]) -> str:
        return "\n\n---\n\n".join(
            f"[Source: {_file_name(c)}]\n{c.chunk.text}"
            for c in chunks
        )

    def _several_documents_note(self, question: str, chunks: List[RankedChunk]) -> str:
        """
        Asks for each document's answer when the question fits several, instead of one picked
        silently. The code decides when: asked to judge for itself, a 3B model also added other
        people's figures to questions that named someone.
        """
        if not fits_several_documents(question, chunks):
            return ""
        names = list(dict.fromkeys(_file_name(c) for c in chunks))
        return (
            f"\n\nThe context comes from {len(names)} different documents: {', '.join(names)}. "
            "They may belong to different people. "
            "If the question says whose document it means, answer only from that one. "
            "If it does not, and the documents give different answers, give the answer from "
            "each document on its own line, starting with the document's file name."
        )

    def _history_block(self, history: List[Message]) -> str:
        if not history:
            return ""
        lines = [f"{m.role.upper()}: {m.content}" for m in history]
        return "CONVERSATION HISTORY:\n" + "\n".join(lines) + "\n\n"

    def build_user_prompt(
        self,
        query: str,
        chunks: List[RankedChunk],
        history: List[Message],
    ) -> str:
        """Generic fallback prompt used for conversational turns and simple cases."""
        hb = self._history_block(history)
        if chunks:
            return (
                f"{hb}"
                f"CONTEXT FROM YOUR DOCUMENTS:\n\n{self._context_block(chunks)}\n\n"
                f"QUESTION: {query}\n\n"
                f"Answer based on the context above:"
                f"{self._several_documents_note(query, chunks)}"
            )
        return f"{hb}{query}"

    def build_extractive_prompt(
        self,
        query: str,
        chunks: List[RankedChunk],
        history: List[Message],
    ) -> str:
        """Focused extraction: find the precise fact that answers the question."""
        hb = self._history_block(history)
        if chunks:
            return (
                f"{hb}"
                f"CONTEXT FROM YOUR DOCUMENTS:\n\n{self._context_block(chunks)}\n\n"
                f"QUESTION: {query}\n\n"
                "Extract the exact answer from the context above. "
                "Be concise and cite the source document. "
                "If the answer is not present, say: 'I could not find this in your documents.'"
                f"{self._several_documents_note(query, chunks)}"
            )
        return f"{hb}{query}"

    def build_descriptive_prompt(
        self,
        query: str,
        chunks: List[RankedChunk],
        history: List[Message],
    ) -> str:
        """Multi-source synthesis: produce a structured, comprehensive answer."""
        hb = self._history_block(history)
        if chunks:
            return (
                f"{hb}"
                f"CONTEXT FROM YOUR DOCUMENTS:\n\n{self._context_block(chunks)}\n\n"
                f"REQUEST: {query}\n\n"
                "Synthesize a comprehensive answer from all provided context sections. "
                "Structure your response clearly (use bullet points or short paragraphs). "
                "Cover all relevant information and cite source documents where appropriate."
            )
        return f"{hb}{query}"
