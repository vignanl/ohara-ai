from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from mimamsa.models import SandboxResult, TableData

# Columns whose string values look like numbers are coerced to float/int.
# The LLM-generated code can rely on numeric dtypes for aggregation.
_PREAMBLE = """\
import pandas as pd
import json
import math
import statistics

_raw = json.loads({tables_json!r})

def _coerce(df):
    # errors='coerce' converts strings to float; skip the column if any NaN
    # is introduced (i.e. it was a genuinely mixed/text column).
    for col in df.columns:
        try:
            converted = pd.to_numeric(df[col], errors='coerce')
            if not converted.isna().any():
                df[col] = converted
        except Exception:
            pass
    return df

{df_assignments}
"""


def _build_script(code: str, tables: list[TableData]) -> str:
    tables_json = json.dumps(
        [{"sheet": t.sheet, "headers": t.headers, "rows": t.rows} for t in tables],
        ensure_ascii=False,
        default=str,
    )
    df_assignments = "\n".join(
        f"df_{i} = _coerce(pd.DataFrame(_raw[{i}]['rows']))"
        for i in range(len(tables))
    )
    return _PREAMBLE.format(tables_json=tables_json, df_assignments=df_assignments) + "\n" + code


def run_in_sandbox(
    code: str,
    tables: list[TableData],
    timeout: int = 10,
) -> SandboxResult:
    """
    Execute LLM-generated pandas code in a subprocess.

    The tables are serialised into the script as a JSON literal so no
    inter-process communication channel is needed. stdout is the answer;
    any non-zero exit or timeout is a failure.
    """
    script = _build_script(code, tables)

    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="mimamsa_sandbox_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(script)

        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return SandboxResult(success=True, output=proc.stdout.strip())
        return SandboxResult(success=False, error=proc.stderr.strip())

    except subprocess.TimeoutExpired:
        return SandboxResult(success=False, error=f"Execution timed out after {timeout}s")
    except Exception as exc:
        return SandboxResult(success=False, error=str(exc))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
