from __future__ import annotations

import fnmatch
import re
from pathlib import Path, PurePosixPath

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


# 将单个路径段内的 glob 通配符（*、?、[...]）转换为不跨 / 的正则片段
def _segment_to_regex(segment: str) -> str:
    out: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and segment[j] in ("!", "^"):
                j += 1
            if j < n and segment[j] == "]":
                j += 1
            while j < n and segment[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
                i += 1
            else:
                inner = segment[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append(f"[{inner}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    return "".join(out)


# 将规范化后的 glob 模式编译为锚定全路径的正则（支持 ** 匹配 0 或多层目录）
def _compile_glob_pattern(norm_pat: str) -> re.Pattern[str]:
    segments = [s for s in norm_pat.split("/") if s]
    parts: list[str] = ["^"]
    for idx, seg in enumerate(segments):
        is_last = idx == len(segments) - 1
        if seg == "**":
            parts.append(".*" if is_last else "(?:.*/)?")
        else:
            parts.append(_segment_to_regex(seg))
            if not is_last:
                parts.append("/")
    parts.append("$")
    return re.compile("".join(parts))


# 去除前导 "./" 与 "/" 而不误删 .env/.kama 等点文件前缀
def _normalize_pattern(pattern: str) -> str:
    norm = pattern.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


# 判断相对 POSIX 路径是否匹配 glob 模式（无路径分隔符时按文件名大小写敏感匹配）
def _matches_glob(rel_posix: str, norm_pat: str, compiled: re.Pattern[str] | None) -> bool:
    if not norm_pat:
        return False
    if compiled is None:
        return fnmatch.fnmatchcase(PurePosixPath(rel_posix).name, norm_pat)
    return compiled.match(rel_posix) is not None


class GlobFilesParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    pattern: str
    path: str = "."
    max_results: int = Field(default=200, ge=1, le=1000)


class GlobFilesTool(BaseTool):
    params_model = GlobFilesParams
    idempotent = True
    read_only = True
    name = "glob_files"
    description = (
        "Find files in the workspace matching a glob pattern (e.g. '**/*.py', 'src/**/test_*.py'). "
        "Skips standard build/cache directories (.git, .venv, node_modules)."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match file paths (e.g. '**/*.py').",
            },
            "path": {
                "type": "string",
                "description": "Relative base directory inside workspace (default '.').",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of paths to return (default 200, max 1000).",
            },
        },
        "required": ["pattern"],
    }

    # 初始化文件匹配工具，可选绑定工作区根目录用于路径边界校验
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._workspace_root = workspace_root

    # 按 glob 模式列出工作区内匹配文件路径，跳过忽略目录、越界链接与目录环
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = GlobFilesParams.model_validate(params)
        if not p.pattern or not p.pattern.strip():
            return ToolResult(
                content="pattern must not be empty",
                is_error=True,
                error_type="validation_error",
            )
        if ".." in Path(p.pattern).parts:
            raise PermissionError(f"path traversal not allowed in pattern: {p.pattern}")

        norm_pat = _normalize_pattern(p.pattern)
        try:
            compiled = (
                _compile_glob_pattern(norm_pat)
                if ("/" in norm_pat or "**" in norm_pat)
                else None
            )
        except re.error as exc:
            return ToolResult(
                content=f"invalid glob pattern: {exc}",
                is_error=True,
                error_type="validation_error",
            )

        ws_root = (
            self._workspace_root if self._workspace_root is not None else Path.cwd()
        ).resolve()
        base = resolve_workspace_path(p.path, ws_root)
        if not base.exists():
            raise FileNotFoundError(f"no such directory: {p.path}")
        if not base.is_dir():
            raise NotADirectoryError(f"not a directory: {p.path}")

        matched: list[str] = []
        visited_dirs: set[Path] = {base.resolve()}
        stack: list[Path] = [base]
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
                    rel_from_base = entry.relative_to(base).as_posix()
                    if _matches_glob(rel_from_base, norm_pat, compiled):
                        matched.append(entry.relative_to(ws_root).as_posix())

        matched.sort()
        if not matched:
            return ToolResult(content="No files matched.")
        truncated = len(matched) > p.max_results
        out = matched[: p.max_results]
        if truncated:
            out.append(f"[truncated: showing {p.max_results} of {len(matched)} files]")
        return ToolResult(content="\n".join(out))
