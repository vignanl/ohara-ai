import hashlib
import logging
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import List, Mapping, Optional, Tuple

from ohara.models import DocumentMeta, RawDocument
from ohara.sources.base import DocumentSource

logger = logging.getLogger(__name__)

# path -> (size_bytes, modified_at, doc_id) from a previous scan
KnownFiles = Mapping[str, Tuple[Optional[int], Optional[datetime], str]]


class LocalFileSystemSource(DocumentSource):
    MIME_FALLBACKS = {
        ".md": "text/markdown",
        ".txt": "text/plain",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".csv": "text/csv",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".epub": "application/epub+zip",
        ".html": "text/html",
        ".htm": "text/html",
    }

    def __init__(
        self,
        root_path: str,
        extensions: List[str],
        known: Optional[KnownFiles] = None,
    ):
        """
        known: optional cache from a previous scan. When a file's size and mtime
        match the cached entry, its sha256 is reused instead of re-reading the file.
        """
        self.root_path = Path(root_path)
        self.extensions = {ext.lower() for ext in extensions}
        self.known = known or {}
        self.failed_paths: set[str] = set()   # files that exist but could not be read

    @staticmethod
    def _is_ignored(path: Path, root: Path) -> bool:
        # Hidden files/dirs (.DS_Store, .git, .Trash) and Office lock files (~$report.docx)
        for part in path.relative_to(root).parts:
            if part.startswith(".") or part.startswith("~$"):
                return True
        return False

    def list_documents(self) -> List[DocumentMeta]:
        self.failed_paths = set()
        docs = []
        for path in self.root_path.rglob("*"):
            if path.suffix.lower() not in self.extensions:
                continue
            if self._is_ignored(path, self.root_path) or not path.is_file():
                continue
            resolved = str(path.resolve())
            try:
                stat = path.stat()
                modified_at = datetime.fromtimestamp(stat.st_mtime)
                cached = self.known.get(resolved)
                if cached and cached[0] == stat.st_size and cached[1] == modified_at:
                    doc_id = cached[2]
                else:
                    doc_id = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as e:
                logger.warning("Cannot read %s: %s", resolved, e)
                self.failed_paths.add(resolved)
                continue
            mime_type = (
                mimetypes.guess_type(str(path))[0]
                or self.MIME_FALLBACKS.get(path.suffix.lower(), "application/octet-stream")
            )
            docs.append(DocumentMeta(
                id=doc_id,
                source="local",
                path=resolved,
                mime_type=mime_type,
                modified_at=modified_at,
                size_bytes=stat.st_size,
            ))
        return docs

    def fetch(self, meta: DocumentMeta) -> RawDocument:
        content = Path(meta.path).read_bytes()
        return RawDocument(meta=meta, content=content)
