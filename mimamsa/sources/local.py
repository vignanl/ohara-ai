import hashlib
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import List

from mimamsa.models import DocumentMeta, RawDocument
from mimamsa.sources.base import DocumentSource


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

    def __init__(self, root_path: str, extensions: List[str]):
        self.root_path = Path(root_path)
        self.extensions = {ext.lower() for ext in extensions}

    def list_documents(self) -> List[DocumentMeta]:
        docs = []
        for path in self.root_path.rglob("*"):
            if path.suffix.lower() not in self.extensions:
                continue
            if not path.is_file():
                continue
            content = path.read_bytes()
            doc_id = hashlib.sha256(content).hexdigest()
            mime_type = (
                mimetypes.guess_type(str(path))[0]
                or self.MIME_FALLBACKS.get(path.suffix.lower(), "application/octet-stream")
            )
            stat = path.stat()
            docs.append(DocumentMeta(
                id=doc_id,
                source="local",
                path=str(path.resolve()),
                mime_type=mime_type,
                modified_at=datetime.fromtimestamp(stat.st_mtime),
                size_bytes=stat.st_size,
            ))
        return docs

    def fetch(self, meta: DocumentMeta) -> RawDocument:
        content = Path(meta.path).read_bytes()
        return RawDocument(meta=meta, content=content)
