"""Tests for Phase 3: table extraction, computation detection, sandbox execution."""
from __future__ import annotations

import json

import pytest

from ohara.codegen.extractor import extract_tables, needs_computation
from ohara.codegen.generator import extract_code
from ohara.codegen.sandbox import run_in_sandbox
from ohara.models import Chunk, RankedChunk, TableData

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ranked(chunk_id: str, text: str, metadata: dict | None = None) -> RankedChunk:
    chunk = Chunk(
        id=chunk_id,
        doc_id="doc-1",
        text=text,
        metadata=metadata or {"source_path": "/docs/test.xlsx", "chunk_type": "table"},
        chunk_type="table",
    )
    return RankedChunk(chunk=chunk, vector_score=0.9, rerank_score=0.85)


def _fence(sheet, headers, rows, schema=None) -> str:
    payload = {"sheet": sheet, "headers": headers, "rows": rows, "schema": schema or {}}
    return f"```ohara-table\n{json.dumps(payload)}\n```"


# ---------------------------------------------------------------------------
# extract_tables
# ---------------------------------------------------------------------------

class TestExtractTables:
    def test_parses_single_fence(self):
        fence = _fence("Sheet1", ["A", "B"], [{"A": "1", "B": "2"}])
        ranked = _ranked("c1", fence)
        tables = extract_tables([ranked])
        assert len(tables) == 1
        assert tables[0].sheet == "Sheet1"
        assert tables[0].headers == ["A", "B"]
        assert tables[0].rows == [{"A": "1", "B": "2"}]

    def test_parses_multiple_fences_in_one_chunk(self):
        f1 = _fence("Jan", ["Month", "Amount"], [{"Month": "Jan", "Amount": "100"}])
        f2 = _fence("Feb", ["Month", "Amount"], [{"Month": "Feb", "Amount": "200"}])
        ranked = _ranked("c1", f1 + "\n\nsome prose\n\n" + f2)
        tables = extract_tables([ranked])
        assert len(tables) == 2
        assert tables[0].sheet == "Jan"
        assert tables[1].sheet == "Feb"

    def test_parses_fences_across_multiple_chunks(self):
        r1 = _ranked("c1", _fence("A", ["X"], [{"X": "1"}]))
        r2 = _ranked("c2", _fence("B", ["Y"], [{"Y": "2"}]))
        tables = extract_tables([r1, r2])
        assert len(tables) == 2

    def test_skips_chunks_without_fences(self):
        ranked = _ranked("c1", "plain prose text with no fences")
        tables = extract_tables([ranked])
        assert tables == []

    def test_skips_malformed_json_fence(self):
        bad = "```ohara-table\nnot valid json\n```"
        ranked = _ranked("c1", bad)
        tables = extract_tables([ranked])
        assert tables == []

    def test_source_path_propagated(self):
        fence = _fence(None, ["Col"], [{"Col": "v"}])
        ranked = _ranked("c1", fence, metadata={"source_path": "/docs/report.pdf", "chunk_type": "table"})
        tables = extract_tables([ranked])
        assert tables[0].source_path == "/docs/report.pdf"
        assert tables[0].chunk_id == "c1"

    def test_empty_chunk_list(self):
        assert extract_tables([]) == []


# ---------------------------------------------------------------------------
# needs_computation
# ---------------------------------------------------------------------------

class TestNeedsComputation:
    def test_total_triggers(self):
        assert needs_computation("what is the total salary for this year")

    def test_average_triggers(self):
        assert needs_computation("average monthly expense")

    def test_how_many_triggers(self):
        assert needs_computation("how many invoices are over 500")

    def test_how_much_triggers(self):
        assert needs_computation("how much did I spend in March")

    def test_highest_triggers(self):
        assert needs_computation("which month had the highest income")

    def test_sum_triggers(self):
        assert needs_computation("sum of all deductions")

    def test_compare_triggers(self):
        assert needs_computation("compare january and february expenses")

    def test_count_triggers(self):
        assert needs_computation("count the number of transactions above 1000")

    def test_prose_query_does_not_trigger(self):
        assert not needs_computation("summarize the contract terms")

    def test_lookup_query_does_not_trigger(self):
        assert not needs_computation("what is the wifi password")

    def test_short_conversational_does_not_trigger(self):
        assert not needs_computation("hello")

    def test_describe_does_not_trigger(self):
        assert not needs_computation("describe the main sections of this document")

    def test_trend_triggers(self):
        assert needs_computation("show me the spending trend over time")

    def test_top_triggers(self):
        assert needs_computation("top 5 expenses last month")


    @pytest.mark.parametrize("q", [
        "How many days of pre-hospitalisation expenses are covered?",
        "What is the sum insured under my health plan?",
        "What is the total premium paid including GST?",
        "How much TDS was deducted by my employer?",
        "What is the maximum loan amount?", "What is the minimum balance?",
        "How many units were consumed in February?", "What percentage is the co-payment?",
        "How many days after the invoices arrive must they be paid?", "What are my total deductions?", "What does the term mean?", "How many seats does the car have?",
        "What is the total amount due on the credit card bill?",
        "How do I stop the screen from dimming?", "How much RAM does the laptop have?",
    ])
    def test_a_number_printed_in_the_document_is_read(self, q):
        assert not needs_computation(q)

    @pytest.mark.parametrize("q", [
        "How much did I spend on electricity?", "How much have we paid for insurance?",
        "Total salary last 6 months", "What were my total withdrawals in March?",
        "How many transactions were above 1000?", "What is the average bill?",
        "Which year had the lowest tax?", "What is the total rent per year?",
        "What is the difference between the two bills?", "Number of payments to the landlord",
        "Largest total over the past three months", "expenses sorted by amount",
        "How many units did we use in the last 6 months?",
    ])
    def test_a_number_worked_out_over_rows_is_computed(self, q):
        assert needs_computation(q)


# ---------------------------------------------------------------------------
# extract_code (generator helper)
# ---------------------------------------------------------------------------

class TestExtractCode:
    def test_extracts_python_fenced_block(self):
        response = "Here is the code:\n```python\nprint(42)\n```\nDone."
        assert extract_code(response) == "print(42)"

    def test_extracts_unfenced_block(self):
        response = "```\nprint('hello')\n```"
        assert extract_code(response) == "print('hello')"

    def test_falls_back_to_raw_response(self):
        response = "print(1 + 1)"
        assert extract_code(response) == "print(1 + 1)"

    def test_strips_whitespace(self):
        response = "```python\n  print(99)  \n```"
        assert extract_code(response) == "print(99)"


# ---------------------------------------------------------------------------
# run_in_sandbox
# ---------------------------------------------------------------------------

class TestRunInSandbox:
    def _table(self, headers, rows) -> TableData:
        return TableData(
            sheet=None,
            headers=headers,
            rows=rows,
            schema={},
            source_path="/tmp/test.csv",
            chunk_id="c1",
        )

    def test_simple_sum(self):
        table = self._table(["amount"], [{"amount": "10"}, {"amount": "20"}, {"amount": "30"}])
        code = "print(df_0['amount'].sum())"
        result = run_in_sandbox(code, [table])
        assert result.success
        assert "60" in result.output

    def test_row_count(self):
        table = self._table(["name"], [{"name": "a"}, {"name": "b"}])
        code = "print(len(df_0))"
        result = run_in_sandbox(code, [table])
        assert result.success
        assert "2" in result.output

    def test_average(self):
        table = self._table(["val"], [{"val": "10"}, {"val": "20"}])
        code = "print(df_0['val'].mean())"
        result = run_in_sandbox(code, [table])
        assert result.success
        assert "15" in result.output

    def test_max_value(self):
        table = self._table(["salary"], [{"salary": "3000"}, {"salary": "5000"}, {"salary": "4000"}])
        code = "print(df_0['salary'].max())"
        result = run_in_sandbox(code, [table])
        assert result.success
        assert "5000" in result.output

    def test_multi_table_access(self):
        t1 = self._table(["x"], [{"x": "1"}])
        t2 = self._table(["y"], [{"y": "2"}])
        code = "print(int(df_0['x'].iloc[0]) + int(df_1['y'].iloc[0]))"
        result = run_in_sandbox(code, [t1, t2])
        assert result.success
        assert "3" in result.output

    def test_syntax_error_returns_failure(self):
        table = self._table(["a"], [{"a": "1"}])
        result = run_in_sandbox("this is not python!!!", [table])
        assert not result.success
        assert result.error

    def test_runtime_error_returns_failure(self):
        table = self._table(["a"], [{"a": "1"}])
        result = run_in_sandbox("print(df_0['nonexistent_col'].sum())", [table])
        assert not result.success

    def test_timeout_returns_failure(self):
        table = self._table(["a"], [{"a": "1"}])
        # Infinite loop; timeout=1s
        result = run_in_sandbox("while True: pass", [table], timeout=1)
        assert not result.success
        assert "timed out" in result.error.lower()

    def test_empty_tables_list(self):
        result = run_in_sandbox("print('ok')", [])
        assert result.success
        assert result.output == "ok"

    def test_column_coercion_to_numeric(self):
        table = self._table(["amount"], [{"amount": "100"}, {"amount": "200"}])
        # If coercion works, sum() should return 300.0 without explicit cast
        code = "print(df_0['amount'].sum())"
        result = run_in_sandbox(code, [table])
        assert result.success
        assert "300" in result.output


# ---------------------------------------------------------------------------
# What a generated script must not be able to do
# ---------------------------------------------------------------------------

_SECRET = "made-up-secret-value"


@pytest.fixture
def _secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", _SECRET)
    env_file = tmp_path / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={_SECRET}\n")
    return env_file


def _run_script(code):
    return run_in_sandbox(code, [TableData(headers=["a"], rows=[{"a": "1"}, {"a": "2"}], sheet=None,
                                           schema={}, source_path="", chunk_id="c")])


def test_script_sees_no_api_keys_in_the_environment(_secrets):
    result = _run_script("import os; print(sorted(os.environ))")
    assert result.success and "PATH" in result.output
    assert "KEY" not in result.output and "OHARA" not in result.output


@pytest.mark.parametrize("code", [
    "print(open(PATH).read())",
    "import os; print(os.read(os.open(PATH, os.O_RDONLY), 999))",
    "import pathlib; print(pathlib.Path(PATH).read_text())",
    "import io; print(io.FileIO(PATH).read())",
    "print(pd.read_csv(PATH, sep='|', header=None))",
    "import os; print(os.listdir(os.path.dirname(PATH)))",
    "import os, sys; print(open(os.path.join(sys.prefix, '..', 'README.md')).read())",
    "open(PATH + '.new', 'w').write('x')",
    "import subprocess; print(subprocess.run(['cat', PATH], capture_output=True))",
    "import os; os.system('cat ' + PATH)",
    "import socket; socket.create_connection(('127.0.0.1', 9), timeout=1)",
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9')",
])
def test_script_cannot_reach_files_programs_or_the_network(_secrets, code):
    result = _run_script(f"PATH = {str(_secrets)!r}\n{code}")
    assert not result.success
    assert _SECRET not in (result.output or "")
    assert "PermissionError" in result.error
    assert not _secrets.with_name(".env.new").exists()


def test_ordinary_pandas_still_works_in_the_sandbox():
    result = _run_script(
        "import datetime, re, collections, decimal\n"
        "d = pd.to_datetime(pd.Series(['2024-01-05', '2024-02-07'])).dt.tz_localize('Asia/Kolkata')\n"
        "g = df_0.assign(m=d.dt.strftime('%b')).groupby('m')['a'].sum()\n"
        "print('₹', g.sum(), statistics.mean(df_0['a']), df_0.describe().shape, g.to_string())"
    )
    assert result.success, result.error
    assert result.output.startswith("₹ 3 1.5")
