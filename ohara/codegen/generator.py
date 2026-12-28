from __future__ import annotations

import re

from ohara.llm.base import LLM
from ohara.models import TableData

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)

CANNOT_ANSWER = "Cannot answer from available data."

_SYSTEM_PROMPT = f"""\
You are a Python data analyst. You write short, correct pandas scripts to answer questions about tabular data.
Rules:
- Use only pandas (already imported as `pd`) and the Python standard library (`math`, `statistics`).
- DataFrames are pre-loaded as df_0, df_1, … matching the table order below.
- All numeric columns have already been cast to their natural types where possible.
- End the script with exactly one `print(...)` call that outputs the final answer as a plain human-readable string.
- Do not add markdown, comments, or explanations — just the code.
- If the question cannot be answered from the data, print: "{CANNOT_ANSWER}"
"""


def _schema_summary(table: TableData, idx: int) -> str:
    name = table.sheet or f"Table {idx}"
    col_types = ", ".join(f"{h} ({table.schema.get(h, '?')})" for h in table.headers)
    return f"df_{idx}: {name!r} — columns: [{col_types}]  ({len(table.rows)} rows)"


def _build_user_prompt(query: str, tables: list[TableData]) -> str:
    schema_block = "\n".join(_schema_summary(t, i) for i, t in enumerate(tables))
    return (
        f"Available tables:\n{schema_block}\n\n"
        f"Question: {query}\n\n"
        "Write the pandas script:"
    )


def extract_code(llm_response: str) -> str:
    """Pull the first Python code block; fall back to the raw response."""
    m = _CODE_BLOCK_RE.search(llm_response)
    return m.group(1).strip() if m else llm_response.strip()


class TableCodeGenerator:
    """Prompt the LLM to write a pandas script; extract the code block."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def generate(self, query: str, tables: list[TableData]) -> str:
        user_prompt = _build_user_prompt(query, tables)
        response = self.llm.generate(_SYSTEM_PROMPT, user_prompt)
        return extract_code(response)
