"""Run the notebooks a pull request changed, without any secret (RepoSentinel).

Cells that need an API key are not run; the notebook is then reported as
"not fully tested". Everything read from the pull request is untrusted: it is
parsed, never passed to a shell.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import nbformat

# ``python -I`` leaves the script's own folder off the path.
sys.path.append(str(Path(__file__).resolve().parent))

from key_gate import DEFS, KeyGate, bound, imports_of, parse  # noqa: E402 -- after the path line

# nbformat ships no type hints.
_nbformat: Any = nbformat

NOTEBOOK_SECONDS = 300
# Leaves room in the 25 minute job for installing and uploading.
TOTAL_SECONDS = 1080
MAX_ERROR = 2000
# Import name to distribution name, where they differ.
DISTRIBUTIONS = {
    "sklearn": "scikit-learn", "PIL": "pillow", "cv2": "opencv-python-headless", "yaml": "pyyaml",
    "bs4": "beautifulsoup4", "dotenv": "python-dotenv", "faiss": "faiss-cpu",
    "llama_index": "llama-index", "sentence_transformers": "sentence-transformers",
    "rank_bm25": "rank-bm25", "langchain_core": "langchain-core",
    "langchain_openai": "langchain-openai", "langchain_community": "langchain-community",
    "pydantic_settings": "pydantic-settings", "presidio_analyzer": "presidio-analyzer",
    "presidio_anonymizer": "presidio-anonymizer", "rouge_score": "rouge-score",
    "huggingface_hub": "huggingface-hub", "prometheus_client": "prometheus-client",
    "psycopg2": "psycopg2-binary", "fitz": "pymupdf", "umap": "umap-learn",
    "skimage": "scikit-image",
}  # fmt: skip
_REQUIREMENT = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9,._-]+\])?"
    r"(\s*(==|>=|<=|~=|!=|<|>)\s*[0-9][0-9A-Za-z.*+!-]*\s*,?)*"
)
_KEY_ERROR = re.compile(r"(?i)api[ _-]?key|_API_KEY|_API_TOKEN|_SECRET_KEY")
_KEY_ERROR_TYPES = {"KeyError", "ValueError", "OpenAIError", "RuntimeError", "ValidationError"}
_AUTH_ERRORS = {"AuthenticationError", "DefaultCredentialsError"}


class CellError(Exception):
    def __init__(self, name: str, message: str) -> None:
        super().__init__(f"{name}: {message}")
        self.name, self.message = name, message


class CellTimedOut(Exception):  # noqa: N818
    pass


class Kernel(Protocol):
    def execute(self, source: str, index: int, timeout: float) -> None: ...

    def close(self) -> None: ...


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements_for(imports: set[str], requirements: str, local: set[str]) -> list[str]:
    """Plain name-and-version requirements only, preferring the repo's own lines."""
    pinned: dict[str, str] = {}
    for line in requirements.splitlines():
        text = line.split("#")[0].strip()
        match = _REQUIREMENT.fullmatch(text)
        if match:
            pinned[_canonical(match.group(1))] = text
    wanted = imports - set(sys.stdlib_module_names) - local - {"__future__"}
    names = {DISTRIBUTIONS.get(name, name) for name in wanted if name.isidentifier()}
    return sorted(pinned.get(_canonical(n), n) for n in names if _REQUIREMENT.fullmatch(n))


def install(specs: list[str]) -> dict[str, str]:
    """Install, one by one if the set fails, and return the exact versions."""
    command = [sys.executable, "-I", "-m", "pip", "install", "--no-cache-dir", "-q"]

    def pip(items: list[str]) -> bool:
        try:
            return subprocess.run([*command, "--", *items], timeout=420).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    if specs and not pip(specs):
        for spec in specs:
            pip([spec])
    versions: dict[str, str] = {}
    for spec in specs:
        name = re.split(r"[\[<>=!~ ]", spec)[0]
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


class NbKernel:
    """A real Jupyter kernel that sees none of the job's environment."""

    def __init__(self, cwd: Path) -> None:
        from nbclient import NotebookClient

        self._nb = _nbformat.v4.new_notebook()
        self._client = NotebookClient(
            self._nb, kernel_name="python3", resources={"metadata": {"path": str(cwd)}}
        )
        keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "HTTPS_PROXY", "HTTP_PROXY",
                "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")  # fmt: skip
        env = {k: os.environ[k] for k in keep if k in os.environ} | {"MPLBACKEND": "Agg"}
        self._context = self._client.setup_kernel(env=env)
        self._context.__enter__()

    def execute(self, source: str, index: int, timeout: float) -> None:
        from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

        cell = _nbformat.v4.new_code_cell(source)
        self._nb.cells.append(cell)
        self._client.timeout = max(int(timeout), 1)
        try:
            self._client.execute_cell(cell, len(self._nb.cells) - 1)
        except CellTimeoutError as exc:
            raise CellTimedOut from exc
        except CellExecutionError as exc:
            raise CellError(exc.ename, exc.evalue) from exc
        except DeadKernelError as exc:
            raise CellError("DeadKernelError", "the kernel died, perhaps out of memory") from exc

    def close(self) -> None:
        self._context.__exit__(None, None, None)


def _needs_key_error(error: CellError) -> bool:
    if error.name in _AUTH_ERRORS:
        return True
    return error.name in _KEY_ERROR_TYPES and bool(_KEY_ERROR.search(error.message))


def _result(path: str, outcome: str = "passed", **fields: Any) -> dict[str, Any]:
    empty = {"failed_cell": None, "error_type": None, "error": None}
    lists: dict[str, Any] = {"skipped": [], "untested": [], "seconds": 0.0, "packages": {}}
    return {"path": path[:500], "outcome": outcome, **empty, **lists, **fields}


def _fail(result: dict[str, Any], index: int | None, name: str, message: str) -> None:
    result.update(outcome="failed", failed_cell=index, error_type=name[:200])
    result["error"] = message[:MAX_ERROR]


def _run_cells(result: dict[str, Any], cells: list[Any], kernel: Kernel, deadline: float) -> None:
    gate = KeyGate()
    for index, cell in enumerate(cells):
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        code, reason = gate.split(cell.source)
        if reason and len(result["skipped"]) < 500:
            note = f"partly run: {reason}" if code else reason
            result["skipped"].append({"cell": index, "reason": note[:300]})
        if code is None:
            continue
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                raise CellTimedOut
            kernel.execute(code, index, remaining)
        except CellTimedOut:
            result.update(outcome="timed out", failed_cell=index, error="time limit reached")
            return
        except CellError as error:
            if not _needs_key_error(error):
                _fail(result, index, error.name, error.message)
                return
            tree = parse(code)
            for statement in tree.body if tree else ():
                if not isinstance(statement, (*DEFS, ast.Import, ast.ImportFrom)):
                    gate.missing |= bound(statement)
            if not reason:
                result["skipped"].append({"cell": index, "reason": "needs an API key"})
    result["untested"] = [
        f"{name}() needs an API key and was never run"[:300] for name in sorted(gate.functions)
    ][:50]
    if result["skipped"] or result["untested"]:
        result["outcome"] = "not fully tested"


def run_notebook(
    root: Path, path: str, new_kernel: Callable[[Path], Kernel], seconds: float
) -> dict[str, Any]:
    """Run one notebook and describe what happened."""
    started = time.monotonic()
    result = _result(path)
    try:
        notebook = _nbformat.read(root / path, as_version=4)
        kernel = new_kernel((root / path).parent)
        try:
            _run_cells(result, notebook.cells, kernel, started + seconds)
        finally:
            kernel.close()
    except Exception as exc:  # a bad file or kernel must still be reported
        _fail(result, None, type(exc).__name__, str(exc))
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


def _code_of(raw: bytes) -> list[tuple[str, str]] | None:
    try:
        cells = _nbformat.reads(raw.decode("utf-8"), as_version=4).cells
        return [(c.cell_type, c.source) for c in cells]
    except Exception:  # unreadable counts as changed, so that it gets reported
        return None


def changed_notebooks(root: Path, base: str, head: str) -> list[str]:
    """Notebooks added or edited since the merge base; metadata edits do not count."""
    merge_base = _git(root, "merge-base", base, head).decode().strip()
    names = _git(
        root, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=AM", merge_base, head
    )
    changed = []
    for name in names.decode("utf-8", "surrogateescape").split("\0"):
        file = root / name
        if not name.endswith(".ipynb") or file.is_symlink() or not file.is_file():
            continue
        if not file.resolve().is_relative_to(root.resolve()):
            continue
        try:
            before = _code_of(_git(root, "show", f"{merge_base}:{name}"))
        except subprocess.CalledProcessError:
            before = None
        if before is None or before != _code_of(file.read_bytes()):
            changed.append(name)
    return changed


def _cell(value: object) -> str:
    """Untrusted text made safe for one table cell of the job summary."""
    text = " ".join(str(value).split())[:200]
    for old, new in (("&", "&amp;"), ("<", "&lt;"), ("`", "'"), ("|", "\\|")):
        text = text.replace(old, new)
    return f"`{text}`" if text else ""


def summary(results: list[dict[str, Any]]) -> str:
    lines = ["## Lesson runs", ""]
    if not results:
        return "\n".join([*lines, "No notebook code changed."])
    lines += ["| Notebook | Result | Seconds | Detail |", "|---|---|---|---|"]
    for r in results:
        notes = [f"cell {s['cell']}: {s['reason']}" for s in r["skipped"]] + r["untested"]
        if r["error"]:
            notes = [f"cell {r['failed_cell']}: {r['error_type']}: {r['error']}"]
        detail = "<br>".join(_cell(note) for note in notes[:20])
        lines.append(f"| {_cell(r['path'])} | {r['outcome']} | {r['seconds']} | {detail} |")
    return "\n".join(lines)


def _run_all(root: Path, paths: list[str]) -> list[dict[str, Any]]:
    requirements = root / "requirements.txt"
    pins = requirements.read_text("utf-8", "replace") if requirements.is_file() else ""
    local = {p.stem for p in root.rglob("*.py")}
    deadline = time.monotonic() + TOTAL_SECONDS
    results = []
    for path in paths:
        sources = [s for kind, s in _code_of((root / path).read_bytes()) or [] if kind == "code"]
        versions = install(requirements_for(imports_of(sources), pins, local))
        seconds = min(NOTEBOOK_SECONDS, deadline - time.monotonic())
        result = run_notebook(root, path, NbKernel, seconds)
        results.append(result | {"packages": versions})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    for name in ("--base", "--head", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    root, out = Path(args.root).resolve(), Path(args.out)
    # Stop notebook or pip output from being read as GitHub workflow commands.
    token = secrets.token_hex(16)
    print(f"::stop-commands::{token}", flush=True)
    try:
        results = _run_all(root, changed_notebooks(root, args.base, args.head))
    finally:
        print(f"::{token}::", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)  # a notebook may have planted a file or a link here
    document = {"schema_version": 1, "head_sha": args.head, "notebooks": results[:200]}
    with out.open("x", encoding="utf-8") as handle:
        json.dump(document, handle)
    text = summary(results)
    if target := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(target, "a", encoding="utf-8", errors="replace") as handle:
            handle.write(text + "\n")
    for result in results:
        print(f"{result['outcome']}: {result['path']!a}")
    return int(any(r["outcome"] in ("failed", "timed out") for r in results))


if __name__ == "__main__":
    sys.exit(main())
