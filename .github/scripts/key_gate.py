"""Static analysis of notebook cells for ``run_lessons.py``: what needs an API key.

Nothing here executes the code; it is only parsed.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

CLIENTS = {
    "OpenAI", "AsyncOpenAI", "AzureOpenAI", "Anthropic", "AsyncAnthropic", "ChatOpenAI",
    "ChatAnthropic", "OpenAIEmbeddings", "ChatGoogleGenerativeAI", "GoogleGenerativeAIEmbeddings",
    "GenerativeModel", "Groq", "Cohere", "Mistral", "Pinecone", "TavilyClient",
}  # fmt: skip
CLIENT_MODULES = {"openai", "anthropic", "genai"}
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def python_only(source: str) -> str:
    """The cell without IPython magics and shell lines."""
    return re.sub(r"(?m)^(\s*)[!%].*$", r"\1pass", source)


def parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(python_only(source))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _walk_now(node: ast.AST) -> Iterable[ast.AST]:
    """Nodes that run when the statement runs: function bodies are left out."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        if not isinstance(current, (*DEFS, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(current))


def _chain(node: ast.expr) -> tuple[str | None, set[str]]:
    """Root name and the names along ``a.b(...).c[0]``."""
    names: set[str] = set()
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        node = node.func if isinstance(node, ast.Call) else node.value
    if isinstance(node, ast.Name):
        names.add(node.id)
        return node.id, names
    return None, names


def bound(node: ast.AST) -> set[str]:
    """Names the statement would create."""
    names: set[str] = set()
    for child in _walk_now(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
        elif isinstance(child, DEFS):
            names.add(child.name)
        elif isinstance(child, ast.alias):
            names.add((child.asname or child.name).split(".")[0])
    return names


class KeyGate:
    """Decides, statement by statement, what can run without an API key."""

    def __init__(self) -> None:
        self.clients: set[str] = set()  # objects that call an API
        self.factories: set[str] = set()  # classes and functions that build them
        self.functions: set[str] = set()  # functions that need the key when called
        self.missing: set[str] = set()  # names a skipped statement would have made

    def split(self, source: str) -> tuple[str | None, str | None]:
        """(code to run or None, why something was left out or None)."""
        tree = parse(source)
        if tree is None:
            return source, None  # let the kernel report the syntax error
        kept: list[ast.stmt] = []
        reasons: list[str] = []
        for statement in tree.body:
            reason = self._visit(statement)
            if reason is None:
                kept.append(statement)
            else:
                reasons.append(reason)
                self.missing |= bound(statement) | self._left_incomplete(statement)
        if not reasons:
            return source, None
        code = ast.unparse(ast.Module(body=kept, type_ignores=[])) if kept else None
        return code, reasons[0]

    def _visit(self, statement: ast.stmt) -> str | None:
        if isinstance(statement, DEFS):
            self._define(statement)
        elif not isinstance(statement, (ast.Import, ast.ImportFrom)):
            reason = self._needs_key(_walk_now(statement))
            if reason:
                return reason
            if self._builds_client(statement):
                self.clients |= bound(statement)
        self.missing -= bound(statement)
        return None

    def _left_incomplete(self, statement: ast.stmt) -> set[str]:
        """Objects a skipped method call would have filled, such as ``store.add(...)``."""
        calls = [n for n in _walk_now(statement) if isinstance(n, ast.Call)]
        roots = {_chain(n.func)[0] for n in calls if isinstance(n.func, ast.Attribute)}
        return {root for root in roots if root in self.clients}

    def _define(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        inside = [n for child in node.body for n in ast.walk(child)]
        local = {t for n in inside if isinstance(n, ast.Assign) and self._builds_client(n)
                 for t in bound(n)} - self.clients  # fmt: skip
        self.clients |= local
        uses = self._needs_key(inside) is not None
        self.clients -= local
        builds = any(isinstance(n, ast.Call) and _chain(n.func)[1] & CLIENTS for n in inside)
        if uses and not isinstance(node, ast.ClassDef):
            self.functions.add(node.name)
        elif uses or builds:
            self.factories.add(node.name)

    def _builds_client(self, node: ast.AST) -> bool:
        for child in _walk_now(node):
            if isinstance(child, ast.Name) and child.id in self.clients:
                return True
            if isinstance(child, ast.Call):
                root, names = _chain(child.func)
                if names & CLIENTS or root in self.factories:
                    return True
        return False

    def _needs_key(self, nodes: Iterable[ast.AST]) -> str | None:
        for node in nodes:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in self.missing:
                    return f"depends on '{node.id}', which a skipped cell would define"
            if not isinstance(node, ast.Call):
                continue
            root, names = _chain(node.func)
            method = isinstance(node.func, ast.Attribute)
            values = [*node.args, *(k.value for k in node.keywords)]
            passed = {v.id for v in values if isinstance(v, ast.Name)}
            if root in self.functions and not method:
                return f"calls '{root}', which needs an API key"
            if names & CLIENTS:
                if method and node.func.attr not in CLIENTS:  # type: ignore[attr-defined]
                    return "calls an API"
            elif method and root in (self.clients | CLIENT_MODULES):
                return "calls an API"
            elif passed & (self.clients | self.functions):
                return "passes an API client to a call"
        return None


def imports_of(sources: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for source in sources:
        tree = parse(source)
        for node in ast.walk(tree) if tree else ():
            if isinstance(node, ast.Import):
                found |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.add(node.module.split(".")[0])
    return found
