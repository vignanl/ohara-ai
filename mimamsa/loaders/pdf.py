import fitz  # pymupdf
from mimamsa.loaders.base import DocumentLoader
from mimamsa.models import RawDocument


class PDFLoader(DocumentLoader):
    def load(self, doc: RawDocument) -> str:
        pdf = fitz.open(stream=doc.content, filetype="pdf")
        pages = []
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"[PAGE {page_num}]\n{text}")
        return "\n\n".join(pages)
