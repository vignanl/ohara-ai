"""
Converter registry for Ohara.
Maps MIME types to Converter instances.

MIME type → Converter mapping:
  text/plain, text/markdown              → TxtConverter
  application/pdf                        → PDFConverter
  application/vnd…wordprocessingml…      → DOCXConverter
  application/vnd…spreadsheetml…        → XLSXConverter
  text/csv, application/csv              → CSVConverter
  application/vnd…presentationml…       → PPTXConverter
  application/epub+zip                   → EPUBConverter
  text/html                              → HTMLConverter
"""
from ohara.converters.base import Converter, ConverterRegistry
from ohara.converters.txt import TxtConverter
from ohara.converters.csv import CSVConverter
from ohara.converters.html import HTMLConverter
from ohara.converters.pdf import PDFConverter
from ohara.converters.docx import DOCXConverter
from ohara.converters.xlsx import XLSXConverter
from ohara.converters.pptx import PPTXConverter
from ohara.converters.epub import EPUBConverter

__all__ = [
    "Converter",
    "ConverterRegistry",
    "build_default_registry",
]


def build_default_registry() -> ConverterRegistry:
    registry = ConverterRegistry()

    txt = TxtConverter()
    registry.register("text/plain", txt)
    registry.register("text/markdown", txt)

    registry.register("application/pdf", PDFConverter())

    docx = DOCXConverter()
    registry.register(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", docx
    )
    registry.register("application/msword", docx)  # .doc — python-docx handles some

    xlsx = XLSXConverter()
    registry.register(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", xlsx
    )
    registry.register("application/vnd.ms-excel", xlsx)

    csv_ = CSVConverter()
    registry.register("text/csv", csv_)
    registry.register("application/csv", csv_)

    pptx = PPTXConverter()
    registry.register(
        "application/vnd.openxmlformats-officedocument.presentationml.presentation", pptx
    )

    registry.register("application/epub+zip", EPUBConverter())

    html = HTMLConverter()
    registry.register("text/html", html)
    registry.register("application/xhtml+xml", html)

    return registry
