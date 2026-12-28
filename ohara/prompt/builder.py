from pathlib import PurePath
from typing import List
from ohara.models import RankedChunk, Message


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
        # File name only: a full path would tell a cloud LLM the user's name and folders
        return "\n\n---\n\n".join(
            f"[Source: {PurePath(c.chunk.metadata.get('source_path') or 'unknown').name}]\n{c.chunk.text}"
            for c in chunks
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
