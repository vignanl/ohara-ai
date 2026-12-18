from typing import List
from mimamsa.chunker.base import Chunker
from mimamsa.models import Chunk


class RecursiveTextChunker(Chunker):
    """
    Splits on paragraph breaks → line breaks → sentence endings → words.
    chunk_size and overlap are measured in whitespace-split word count.
    """

    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap

    def _split(self, text: str) -> List[str]:
        for sep in self.SEPARATORS:
            if sep in text:
                parts = text.split(sep)
                return [p.strip() for p in parts if p.strip()]
        return [text]

    def chunk(self, text: str, doc_metadata: dict) -> List[Chunk]:
        doc_id = doc_metadata.get("id", "unknown")
        source_path = doc_metadata.get("path", "unknown")

        segments = self._split(text)
        chunks: List[Chunk] = []
        current_words: List[str] = []
        overlap_buffer: List[str] = []
        chunk_index = 0

        def flush():
            nonlocal current_words, overlap_buffer, chunk_index
            if not current_words:
                return
            chunk_text = " ".join(overlap_buffer + current_words)
            chunks.append(Chunk(
                id=f"{doc_id}::chunk_{chunk_index}",
                doc_id=doc_id,
                text=chunk_text,
                metadata={
                    "chunk_index": chunk_index,
                    "source_path": source_path,
                    "source": doc_metadata.get("source", "local"),
                },
            ))
            all_words = (overlap_buffer + current_words)
            overlap_buffer = all_words[-self.overlap:] if len(all_words) > self.overlap else all_words
            current_words = []
            chunk_index += 1

        for segment in segments:
            for word in segment.split():
                current_words.append(word)
                if len(current_words) >= self.chunk_size:
                    flush()

        if current_words:
            flush()

        return chunks
