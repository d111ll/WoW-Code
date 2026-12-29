from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

_MAX_BYTES = 512 * 1024  # 512 KB


class ReadFileParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    line_numbers: bool = False


class ReadFileTool(BaseTool):
    params_model = ReadFileParams
    idempotent = True
    read_only = True
    name = "read_file"
    description = (
        "Read the text content of a file inside the workspace. "
        "Supports optional 1-based inclusive line pagination (start_line / end_line) "
        "and line number prefixes (line_numbers=true). Files larger than 512 KB are truncated."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file (relative to current working directory).",
            },
            "start_line": {
                "type": "integer",
                "description": "Optional 1-based start line (inclusive). Enables line numbers.",
            },
            "end_line": {
                "type": "integer",
                "description": "Optional 1-based end line (inclusive). Enables line numbers.",
            },
            "line_numbers": {
                "type": "boolean",
                "description": "When true, prefix each line with its 1-based line number.",
            },
        },
        "required": ["path"],
    }

    # 初始化读取工具，可选绑定工作区根目录用于路径边界校验
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._workspace_root = workspace_root

    # 读取工作区内文件内容；支持按行分页与行号前缀；超 512KB 截断；拦截越界路径与符号链接逃逸
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = ReadFileParams.model_validate(params)
        if p.start_line is not None and p.end_line is not None and p.end_line < p.start_line:
            return ToolResult(
                content=f"end_line ({p.end_line}) must be >= start_line ({p.start_line})",
                is_error=True,
                error_type="validation_error",
            )
        path = resolve_workspace_path(p.path, self._workspace_root)
        raw = path.read_bytes()  # raises FileNotFoundError if absent

        paginated = p.start_line is not None or p.end_line is not None or p.line_numbers
        if not paginated:
            truncated = len(raw) > _MAX_BYTES
            text = raw[:_MAX_BYTES].decode("utf-8", errors="replace")
            if truncated:
                text += "\n[truncated]"
            return ToolResult(content=text)

        text_full = raw.decode("utf-8", errors="replace")
        all_lines = text_full.splitlines()
        total = len(all_lines)
        start = p.start_line or 1
        end = min(p.end_line or total, total)
        if start > total:
            return ToolResult(content=f"[empty range: file has {total} line(s)]")
        numbered = [f"{idx}: {all_lines[idx - 1]}" for idx in range(start, end + 1)]
        output = "\n".join(numbered)
        if len(output.encode("utf-8")) > _MAX_BYTES:
            output = output.encode("utf-8")[:_MAX_BYTES].decode("utf-8", errors="replace")
            output += "\n[truncated]"
        elif end < total:
            output += f"\n[showing lines {start}-{end} of {total}]"
        return ToolResult(content=output)
