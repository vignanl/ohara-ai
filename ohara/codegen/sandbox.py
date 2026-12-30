from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from ohara.models import SandboxResult, TableData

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

# Runs after the imports and before the LLM's code. Audit hooks cannot be removed once added.
_GUARD = """
def _install_guard():
    import os, sys, sysconfig
    fspath, realpath, sep = os.fspath, os.path.realpath, os.sep
    fsdecode, writing = os.fsdecode, os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
    roots = {sys.prefix, sys.base_prefix, sysconfig.get_path("stdlib"), "/usr/share/zoneinfo"}
    roots = tuple(realpath(r) + sep for r in roots) + (realpath(__file__),)
    blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.fork",
               "os.spawn", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link",
               "os.symlink", "os.truncate", "os.chmod", "os.chown", "shutil.", "ctypes.",
               "sqlite3.", "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.")

    def guard(event, args):
        if event.startswith(blocked):
            raise PermissionError("not allowed in a table script: " + event)
        if event in ("open", "os.listdir", "os.scandir"):
            path = args[0]
            if event == "open" and args[2] and args[2] & writing:
                raise PermissionError("a table script may not write files")
            if isinstance(path, int):
                return
            path = realpath(fsdecode(fspath(path if path is not None else ".")))
            if not (path + sep).startswith(roots) and path not in roots:
                raise PermissionError("a table script may not read files")

    sys.addaudithook(guard)

_install_guard()
del _install_guard
"""

# Everything else in the environment, API keys above all, stays out of the script's reach.
_ENV_KEPT = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP")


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
    return _PREAMBLE.format(tables_json=tables_json, df_assignments=df_assignments) + _GUARD + "\n" + code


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

    The code is written by an LLM that has read the user's documents, so a document could try
    to steer it. It therefore gets no environment variables (API keys) and may not read or
    write files, open connections or start programs. This stops ordinary Python from doing
    so; it is not a boundary against a determined exploit of the interpreter.
    """
    script = _build_script(code, tables)

    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="ohara_sandbox_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(script)

        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={k: os.environ[k] for k in _ENV_KEPT if k in os.environ},
            cwd=tempfile.gettempdir(),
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
