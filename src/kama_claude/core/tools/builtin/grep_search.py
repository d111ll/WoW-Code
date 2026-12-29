from __future__ import annotations

import fnmatch
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".idea",
        "dist",
        "build",
    }
)
_MAX_FILE_BYTES = 1 * 1024 * 1024  # 1 MB 单文件上限
_MAX_LINE_CHARS = 300


class GrepSearchParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    pattern: str
    path: str = "."
    include: str = ""
    case_sensitive: bool = True
    literal: bool = False
    max_results: int = Field(default=100, ge=1, le=500)


class GrepSearchTool(BaseTool):
    params_model = GrepSearchParams
    idempotent = True
    read_only = True
    name = "grep_search"
    description = (
        "Search text or regex patterns across files in the workspace. "
        "Skips binary files and standard build/cache directories (.git, .venv, node_modules). "
        "Returns matches formatted as 'path:line: content'."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern (or literal text when literal=true) to search for.",
            },
            "path": {
                "type": "string",
                "description": "Relative file or directory inside workspace (default '.').",
            },
            "include": {
                "type": "string",
                "description": "Optional filename glob filter, e.g. '*.py' or '*.ts'.",
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Whether search is case-sensitive (default true).",
            },
            "literal": {
                "type": "boolean",
                "description": "Treat pattern as a fixed literal string instead of regex.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of matching lines to return (default 100, max 500).",
            },
        },
        "required": ["pattern"],
    }

    # 初始化内容搜索工具，可选绑定工作区根目录用于路径边界校验
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._workspace_root = workspace_root

    # 递归收集工作区内的安全候选文件列表，跳过忽略目录、越界链接与目录环
    def _iter_files(self, target: Path, ws_root: Path, include: str) -> list[Path]:
        if target.is_file():
            return [target]
        files: list[Path] = []
        visited_dirs: set[Path] = {target.resolve()}
        stack: list[Path] = [target]
        while stack:
            current = stack.pop()
            try:
                entries = sorted(current.iterdir(), key=lambda e: e.name, reverse=True)
            except OSError:
                continue
            for entry in entries:
                if entry.name in _IGNORED_DIRS:
                    continue
                try:
                    resolved = entry.resolve()
                    if not resolved.is_relative_to(ws_root):
                        continue
                except (OSError, RuntimeError):
                    continue
                if entry.is_dir():
                    if resolved in visited_dirs:
                        continue
                    visited_dirs.add(resolved)
                    stack.append(entry)
                elif entry.is_file():
                    if include and not fnmatch.fnmatch(entry.name, include):
                        continue
                    files.append(entry)
        files.sort(key=lambda p: p.relative_to(ws_root).as_posix())
        return files

    # 在工作区文件内搜索匹配行，返回 path:line: text 格式结果
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = GrepSearchParams.model_validate(params)
        if not p.pattern:
            return ToolResult(
                content="pattern must not be empty",
                is_error=True,
                error_type="validation_error",
            )
        flags = 0 if p.case_sensitive else re.IGNORECASE
        expr = re.escape(p.pattern) if p.literal else p.pattern
        try:
            regex = re.compile(expr, flags)
        except re.error as exc:
            return ToolResult(
                content=f"invalid regex pattern: {exc}",
                is_error=True,
                error_type="validation_error",
            )

        ws_root = (
            self._workspace_root if self._workspace_root is not None else Path.cwd()
        ).resolve()
        target = resolve_workspace_path(p.path, ws_root)
        if not target.exists():
            raise FileNotFoundError(f"no such path: {p.path}")

        matches: list[str] = []
        truncated = False
        for file_path in self._iter_files(target, ws_root, p.include):
            try:
                if file_path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                raw = file_path.read_bytes()
            except OSError:
                continue
            if len(raw) > _MAX_FILE_BYTES or b"\x00" in raw[:8192]:
                continue
            rel = file_path.relative_to(ws_root).as_posix()
            text = raw.decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    snippet = (
                        line[:_MAX_LINE_CHARS] + "…" if len(line) > _MAX_LINE_CHARS else line
                    )
                    matches.append(f"{rel}:{lineno}: {snippet}")
                    if len(matches) >= p.max_results:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return ToolResult(content="No matches found.")
        if truncated:
            matches.append(f"[truncated at {p.max_results} matches]")
        return ToolResult(content="\n".join(matches))
