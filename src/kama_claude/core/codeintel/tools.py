from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from kama_claude.core.codeintel.lsp_client import LspLocation
from kama_claude.core.codeintel.manager import CodeIntelManager
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

_MAX_PREVIEW_BYTES = 2 * 1024 * 1024  # 2 MB


# 拒绝布尔值被 Pydantic v2 隐式转换为整数
def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected integer, not boolean")
    return value


# 要求严格布尔值，防止 Pydantic v2 将字符串如 "false" 隐式转换
def _require_strict_bool(value: Any) -> Any:
    if not isinstance(value, bool):
        raise ValueError("expected boolean")
    return value


# 判断路径是否严格位于工作区根目录内
def _is_path_in_workspace(path: Path, workspace_root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(workspace_root.resolve())
    except OSError:
        return False


# 仅对位于工作区内且未超大小上限的文件读取指定 1-based 行内容摘要（纵深防御防越界泄密）
def _read_line_preview(
    path: Path,
    line_1based: int,
    workspace_root: Path,
    max_chars: int = 120,
) -> str:
    try:
        resolved = path.resolve()
        if not resolved.is_relative_to(workspace_root.resolve()):
            return ""
        if resolved.stat().st_size > _MAX_PREVIEW_BYTES:
            return ""
        lines = resolved.read_bytes().decode("utf-8", errors="replace").splitlines()
        if 1 <= line_1based <= len(lines):
            text = lines[line_1based - 1].strip()
            return text[: max_chars - 3] + "..." if len(text) > max_chars else text
    except OSError:
        pass
    return ""


# 将位置列表格式化为人类与模型均高信噪比的路径:行:列 + 代码片段列表（严格过滤工作区外路径）
def _format_locations(
    locations: list[LspLocation],
    workspace_root: Path,
    *,
    max_items: int = 50,
) -> list[str]:
    ws_root = workspace_root.resolve()
    out: list[str] = []
    for loc in locations[:max_items]:
        try:
            resolved = loc.path.resolve()
            if not resolved.is_relative_to(ws_root):
                continue
            rel = resolved.relative_to(ws_root).as_posix()
        except (OSError, ValueError):
            continue
        preview = _read_line_preview(resolved, loc.line, ws_root)
        if preview:
            out.append(f"- {rel}:{loc.line}:{loc.column}: {preview}")
        else:
            out.append(f"- {rel}:{loc.line}:{loc.column}")
    if len(locations) > max_items:
        out.append(f"... (+{len(locations) - max_items} more locations omitted)")
    return out


class GoToDefinitionParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str
    line: int
    column: int

    # 校验行列号不是布尔类型
    @field_validator("line", "column", mode="before")
    @classmethod
    def _validate_not_bool(cls, v: Any) -> Any:
        return _reject_bool(v)


class GoToDefinitionTool(BaseTool):
    params_model = GoToDefinitionParams
    idempotent = True
    read_only = True
    name = "go_to_definition"
    description = (
        "Jump to the definition(s) of the symbol at a 1-based (line, column) position "
        "in a workspace file. Uses the language server (LSP) when available, with automatic "
        "fallback to static AST/symbol indexing."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the source file inside the workspace.",
            },
            "line": {
                "type": "integer",
                "description": "1-based line number of the symbol.",
            },
            "column": {
                "type": "integer",
                "description": "1-based column number of the symbol on that line.",
            },
        },
        "required": ["path", "line", "column"],
    }

    # 初始化定义跳转工具并绑定 CodeIntelManager
    def __init__(
        self,
        manager: CodeIntelManager,
        workspace_root: Path | None = None,
    ) -> None:
        self._manager = manager
        self._workspace_root = workspace_root or manager.workspace_root

    # 执行工作区边界校验并定位符号定义
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = GoToDefinitionParams.model_validate(params)
        if p.line < 1 or p.column < 1:
            return ToolResult(
                content="line and column must be >= 1 (1-based coordinates)",
                is_error=True,
                error_type="validation_error",
            )
        target = resolve_workspace_path(p.path, self._workspace_root)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {p.path}")

        res = await self._manager.go_to_definition(target, p.line, p.column)
        ws_root = self._workspace_root.resolve()
        in_ws_locs = [loc for loc in res.locations if _is_path_in_workspace(loc.path, ws_root)]
        if not in_ws_locs:
            extra = f" ({res.note})" if res.note else ""
            sym_info = f" for '{res.symbol}'" if res.symbol else ""
            return ToolResult(
                content=f"No definition found{sym_info} at {p.path}:{p.line}:{p.column} "
                f"[{res.backend}]{extra}"
            )
        lines = [
            f"Definitions for {p.path}:{p.line}:{p.column} "
            f"[{res.backend}] ({len(in_ws_locs)} found):"
        ]
        if res.note:
            lines.append(f"Note: {res.note}")
        lines.extend(_format_locations(in_ws_locs, ws_root, max_items=30))
        return ToolResult(content="\n".join(lines))


class FindReferencesParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str
    line: int
    column: int
    include_declaration: bool = True
    max_results: int = 50

    # 校验整型参数不是布尔类型
    @field_validator("line", "column", "max_results", mode="before")
    @classmethod
    def _validate_not_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    # 校验 include_declaration 为严格布尔值
    @field_validator("include_declaration", mode="before")
    @classmethod
    def _validate_strict_bool(cls, v: Any) -> Any:
        return _require_strict_bool(v)


class FindReferencesTool(BaseTool):
    params_model = FindReferencesParams
    idempotent = True
    read_only = True
    name = "find_references"
    description = (
        "Find all references across the workspace to the symbol at a 1-based (line, column) "
        "position. Uses the language server (LSP) when available, with automatic fallback to "
        "static workspace reference search."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the source file inside the workspace.",
            },
            "line": {
                "type": "integer",
                "description": "1-based line number of the symbol.",
            },
            "column": {
                "type": "integer",
                "description": "1-based column number of the symbol on that line.",
            },
            "include_declaration": {
                "type": "boolean",
                "description": "Include the declaration site itself (default true).",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of references to return (1..200, default 50).",
            },
        },
        "required": ["path", "line", "column"],
    }

    # 初始化引用查找工具并绑定 CodeIntelManager
    def __init__(
        self,
        manager: CodeIntelManager,
        workspace_root: Path | None = None,
    ) -> None:
        self._manager = manager
        self._workspace_root = workspace_root or manager.workspace_root

    # 执行工作区边界校验并检索符号引用
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = FindReferencesParams.model_validate(params)
        if p.line < 1 or p.column < 1:
            return ToolResult(
                content="line and column must be >= 1 (1-based coordinates)",
                is_error=True,
                error_type="validation_error",
            )
        if not (1 <= p.max_results <= 200):
            return ToolResult(
                content="max_results must be between 1 and 200",
                is_error=True,
                error_type="validation_error",
            )
        target = resolve_workspace_path(p.path, self._workspace_root)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {p.path}")

        res = await self._manager.find_references(
            target,
            p.line,
            p.column,
            include_declaration=p.include_declaration,
            max_results=p.max_results,
        )
        ws_root = self._workspace_root.resolve()
        in_ws_locs = [loc for loc in res.locations if _is_path_in_workspace(loc.path, ws_root)]
        if not in_ws_locs:
            extra = f" ({res.note})" if res.note else ""
            sym_info = f" for '{res.symbol}'" if res.symbol else ""
            return ToolResult(
                content=f"No references found{sym_info} at {p.path}:{p.line}:{p.column} "
                f"[{res.backend}]{extra}"
            )
        lines = [
            f"References for {p.path}:{p.line}:{p.column} "
            f"[{res.backend}] ({len(in_ws_locs)} found):"
        ]
        if res.note:
            lines.append(f"Note: {res.note}")
        lines.extend(_format_locations(in_ws_locs, ws_root, max_items=p.max_results))
        return ToolResult(content="\n".join(lines))


class GetDiagnosticsParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str = ""
    severity: Literal["all", "error", "warning"] = "all"


class GetDiagnosticsTool(BaseTool):
    params_model = GetDiagnosticsParams
    idempotent = True
    read_only = True
    name = "get_diagnostics"
    description = (
        "Get language server (LSP) diagnostics (errors, warnings, info) for a specific "
        "workspace file, or omit path to inspect cached diagnostics across open files. "
        "Falls back to Python AST syntax checking when no Python LSP server is installed."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Optional relative path to a file inside the workspace. "
                    "Leave empty to return cached diagnostics across active files."
                ),
            },
            "severity": {
                "type": "string",
                "enum": ["all", "error", "warning"],
                "description": "Minimum diagnostic severity filter (default 'all').",
            },
        },
        "required": [],
    }

    # 初始化诊断查询工具并绑定 CodeIntelManager
    def __init__(
        self,
        manager: CodeIntelManager,
        workspace_root: Path | None = None,
    ) -> None:
        self._manager = manager
        self._workspace_root = workspace_root or manager.workspace_root

    # 校验可选路径并返回结构化诊断摘要
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = GetDiagnosticsParams.model_validate(params)
        target: Path | None = None
        if p.path.strip():
            target = resolve_workspace_path(p.path, self._workspace_root)
            if not target.is_file():
                raise FileNotFoundError(f"file not found: {p.path}")

        res = await self._manager.get_diagnostics(
            target,
            severity=p.severity,
            force_sync=target is not None,
        )
        scope = p.path.strip() or "workspace"
        ws_root = self._workspace_root.resolve()
        in_ws_diags = [d for d in res.diagnostics if _is_path_in_workspace(d.path, ws_root)]
        if not in_ws_diags:
            extra = f" ({res.note})" if res.note else ""
            return ToolResult(
                content=f"No diagnostics for {scope} (severity={p.severity}) [{res.backend}]{extra}"
            )
        err_cnt = sum(1 for d in in_ws_diags if d.severity == "error")
        warn_cnt = sum(1 for d in in_ws_diags if d.severity == "warning")
        lines = [
            f"Diagnostics for {scope} [{res.backend}]: "
            f"{err_cnt} error(s), {warn_cnt} warning(s), {len(in_ws_diags)} shown"
        ]
        if res.note:
            lines.append(f"Note: {res.note}")
        for d in in_ws_diags:
            rel = d.path.resolve().relative_to(ws_root).as_posix()
            meta_parts = [x for x in (d.source, d.code) if x]
            meta = f" ({':'.join(meta_parts)})" if meta_parts else ""
            lines.append(f"- {rel}:{d.line}:{d.column} [{d.severity}] {d.message}{meta}")
        if res.total_count > len(in_ws_diags):
            lines.append(
                f"... (+{res.total_count - len(in_ws_diags)} more diagnostics omitted)"
            )
        return ToolResult(content="\n".join(lines))


class RepoMapParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str = ""
    max_files: int = 30
    max_tokens: int = 2000
    focus_files: list[str] = []

    # 校验整型参数不是布尔类型
    @field_validator("max_files", "max_tokens", mode="before")
    @classmethod
    def _validate_not_bool(cls, v: Any) -> Any:
        return _reject_bool(v)


class RepoMapTool(BaseTool):
    params_model = RepoMapParams
    idempotent = True
    read_only = True
    name = "repo_map"
    description = (
        "Generate a compact Aider-style repository symbol and dependency map ranked by "
        "cross-file reference centrality. Use this to orient yourself in a codebase quickly "
        "using minimal tokens."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Optional relative subdirectory inside the workspace to scope map.",
            },
            "max_files": {
                "type": "integer",
                "description": "Maximum number of files to include (1..100, default 30).",
            },
            "max_tokens": {
                "type": "integer",
                "description": "Approximate token budget for the output (200..8000, default 2000).",
            },
            "focus_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of relative file paths to boost in ranking.",
            },
        },
        "required": [],
    }

    # 初始化仓库地图工具并绑定 CodeIntelManager
    def __init__(
        self,
        manager: CodeIntelManager,
        workspace_root: Path | None = None,
    ) -> None:
        self._manager = manager
        self._workspace_root = workspace_root or manager.workspace_root

    # 校验路径范围与焦点文件并生成压缩符号依赖地图
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = RepoMapParams.model_validate(params)
        if not (1 <= p.max_files <= 100):
            return ToolResult(
                content="max_files must be between 1 and 100",
                is_error=True,
                error_type="validation_error",
            )
        if not (200 <= p.max_tokens <= 8000):
            return ToolResult(
                content="max_tokens must be between 200 and 8000",
                is_error=True,
                error_type="validation_error",
            )
        scan_root: Path | None = None
        if p.path.strip():
            scan_root = resolve_workspace_path(p.path, self._workspace_root)
            if not scan_root.exists():
                raise FileNotFoundError(f"path not found: {p.path}")
        resolved_focus: list[Path] = []
        for fp in p.focus_files:
            if isinstance(fp, str) and fp.strip():
                resolved_focus.append(resolve_workspace_path(fp, self._workspace_root))

        content = await self._manager.build_repo_map(
            scan_root=scan_root,
            max_files=p.max_files,
            max_tokens=p.max_tokens,
            focus_files=resolved_focus,
        )
        return ToolResult(content=content)
