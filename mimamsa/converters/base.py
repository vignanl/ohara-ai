from abc import ABC, abstractmethod
from mimamsa.models import RawDocument, HybridDocument


class Converter(ABC):
    @abstractmethod
    def convert(self, raw: RawDocument) -> HybridDocument: ...


class ConverterRegistry:
    def __init__(self) -> None:
        self._converters: dict[str, Converter] = {}

    def register(self, mime_type: str, converter: Converter) -> None:
        self._converters[mime_type] = converter

    def get(self, mime_type: str) -> Converter:
        converter = self._converters.get(mime_type)
        if converter is None:
            raise ValueError(f"No converter registered for MIME type: {mime_type!r}")
        return converter

    def can_handle(self, mime_type: str) -> bool:
        return mime_type in self._converters

    @classmethod
    def default(cls) -> "ConverterRegistry":
        """Return a registry pre-loaded with all built-in converters."""
        from mimamsa.converters.pdf import PDFConverter
        from mimamsa.converters.docx import DOCXConverter
        from mimamsa.converters.xlsx import XLSXConverter
        from mimamsa.converters.csv import CSVConverter
        from mimamsa.converters.txt import TxtConverter as TXTConverter
        from mimamsa.converters.html import HTMLConverter
        from mimamsa.converters.pptx import PPTXConverter
        from mimamsa.converters.epub import EPUBConverter

        registry = cls()
        registry.register("application/pdf", PDFConverter())
        registry.register("application/vnd.openxmlformats-officedocument.wordprocessingml.document", DOCXConverter())
        registry.register("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", XLSXConverter())
        registry.register("text/csv", CSVConverter())
        registry.register("text/plain", TXTConverter())
        registry.register("text/html", HTMLConverter())
        registry.register("application/vnd.openxmlformats-officedocument.presentationml.presentation", PPTXConverter())
        registry.register("application/epub+zip", EPUBConverter())
        return registry
