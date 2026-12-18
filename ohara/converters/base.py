from abc import ABC, abstractmethod
from ohara.models import RawDocument, HybridDocument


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
        from ohara.converters import build_default_registry
        return build_default_registry()
