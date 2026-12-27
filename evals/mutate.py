"""
Do the tests notice when the scorer is wrong? Puts one small bug at a time into a copy of the
scoring code (`<` becomes `<=`, `and` becomes `or`, 1 becomes 2, a `not` disappears...) and
runs the eval tests against it. A bug no test notices "survives" and is listed: either a
missing test, or a change that makes no difference.

    python -m evals.mutate                     # all scoring code
    python -m evals.mutate evals/metrics.py    # one file

Works on a temporary copy; the repo is not touched.
"""
from __future__ import annotations

import ast
import copy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ["tests/test_eval_metrics.py", "tests/test_eval_values.py", "tests/test_eval_generation.py",
         "tests/test_eval_controls.py", "tests/test_eval_datasets.py"]
# File -> functions to break (None: all of them)
TARGETS: dict[str, set[str] | None] = {
    "evals/metrics.py": None,
    "evals/values.py": None,
    "evals/judge.py": None,
    "evals/controls.py": None,
    "evals/datasets.py": {"_sentences", "gold_sections", "gold_needle", "fingerprint", "load_personal_in"},
    "evals/run_eval.py": {"evaluate_question", "generate_answers", "check_ingest", "require_recordable",
                          "with_retries", "grade_answer", "has_values", "parallel"},
}
SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
        ast.And: ast.Or, ast.Or: ast.And, ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
        ast.Div: ast.Mult}


def _variants(node: ast.AST):
    """(description, function that applies the bug to an equal node)"""
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            if new := SWAP.get(type(op)):
                yield f"{type(op).__name__} -> {new.__name__}", lambda n, i=i, new=new: n.ops.__setitem__(i, new())
    elif isinstance(node, (ast.BoolOp, ast.BinOp)) and (new := SWAP.get(type(node.op))):
        yield f"{type(node.op).__name__} -> {new.__name__}", lambda n: setattr(n, "op", new())
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield "not removed", lambda n: setattr(n, "op", ast.UAdd()) or setattr(
            n, "operand", ast.Call(ast.Name("bool", ast.Load()), [n.operand], []))
    elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
        yield f"{node.value} -> {not node.value}", lambda n: setattr(n, "value", not n.value)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        yield f"{node.value} -> {node.value + 1}", lambda n: setattr(n, "value", n.value + 1)
    elif isinstance(node, ast.IfExp):
        yield "if/else swapped", lambda n: n.__dict__.update(body=n.orelse, orelse=n.body)
    elif isinstance(node, (ast.Continue, ast.Break)):
        yield f"{type(node).__name__.lower()} removed", None


def mutants(source: str, functions: set[str] | None):
    """(line, description, broken source)"""
    tree = ast.parse(source)
    scope = [n for n in tree.body if functions is None or getattr(n, "name", None) in functions]
    wanted = {id(n) for top in scope for n in ast.walk(top)}
    for index, node in enumerate(ast.walk(tree)):
        if id(node) not in wanted:
            continue
        for what, apply in _variants(node):
            broken = copy.deepcopy(tree)
            twin = next(n for i, n in enumerate(ast.walk(broken)) if i == index)
            if apply is None:
                class Drop(ast.NodeTransformer):
                    def visit(self, n):
                        return ast.Pass() if n is twin else self.generic_visit(n)
                broken = Drop().visit(broken)
            else:
                apply(twin)
            yield node.lineno, what, ast.unparse(ast.fix_missing_locations(broken))


def tests_pass(work: Path) -> bool:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *TESTS],
                           cwd=work, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:   # an endless loop is noticed too
        return False
    return r.returncode == 0


def main() -> int:
    targets = {t: TARGETS[t] for t in sys.argv[1:]} or TARGETS
    survived = total = 0
    with tempfile.TemporaryDirectory(prefix="ohara-mutate-") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            ".venv", ".git", "data", "runs", "__pycache__", ".env"))
        if not tests_pass(work):
            print("The tests fail without any bug added; fix that first.")
            return 2
        for name, functions in targets.items():
            path, source = work / name, (ROOT / name).read_text()
            for line, what, broken in mutants(source, functions):
                path.write_text(broken)
                total += 1
                if tests_pass(work):
                    survived += 1
                    print(f"SURVIVED {name}:{line}  {what}   | {source.splitlines()[line - 1].strip()}", flush=True)
            path.write_text(source)
            print(f"{name}: done, {total} bugs tried so far, {survived} not noticed", flush=True)
    print(f"\n{total - survived} of {total} bugs were noticed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
