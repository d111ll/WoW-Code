from __future__ import annotations

import difflib
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin._paths import resolve_workspace_path

logger = logging.getLogger(__name__)
_MAX_BYTES = 1 * 1024 * 1024  # 1 MB


class EditFileParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str
    old_string: str
    new_string: str
    replace_all: bool = False


class EditFileTool(BaseTool):
    params_model = EditFileParams
    idempotent = False
    read_only = False
    name = "edit_file"
    description = (
        "Perform an exact search-and-replace edit on an existing file inside the workspace. "
        "By default old_string must match uniquely; set replace_all=true to replace all "
        "occurrences. Returns a unified diff of the applied change."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the existing file inside the workspace.",
            },
            "old_string": {
                "type": "string",
                "description": "Exact literal text to search for and replace.",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text (may be empty to delete old_string).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring a unique match.",
            },
        },
        "required": ["path", "old_string", "new_string"],
    }

    # 初始化增量编辑工具，可选绑定工作区根目录、写入前快照回调与编辑后诊断回调
    def __init__(
        self,
        workspace_root: Path | None = None,
        *,
        on_before_write: Callable[[Path], None] | None = None,
        on_after_edit: Callable[[Path], Awaitable[str]] | None = None,
    ) -> None:
        self._workspace_root = workspace_root
        self._on_before_write = on_before_write
        self._on_after_edit = on_after_edit

    # 对工作区内已有文件执行精确替换并保持原换行风格（LF/CRLF），返回 unified diff
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = EditFileParams.model_validate(params)
        old_norm = p.old_string.replace("\r\n", "\n")
        new_norm = p.new_string.replace("\r\n", "\n")
        if not old_norm:
            return ToolResult(
                content="old_string must not be empty",
                is_error=True,
                error_type="validation_error",
            )
        if old_norm == new_norm:
            return ToolResult(
                content="new_string must differ from old_string",
                is_error=True,
                error_type="validation_error",
            )

        path = resolve_workspace_path(p.path, self._workspace_root)
        file_size = path.stat().st_size  # raises FileNotFoundError if absent
        if file_size > _MAX_BYTES:
            return ToolResult(
                content=f"file too large to edit: {file_size} bytes (limit 1 MB)",
                is_error=True,
                error_type="validation_error",
            )
        raw = path.read_bytes()
        newline = "\r\n" if b"\r\n" in raw else "\n"
        original = raw.decode("utf-8").replace("\r\n", "\n")

        count = original.count(old_norm)
        if count == 0:
            return ToolResult(
                content=f"old_string not found in {p.path}",
                is_error=True,
                error_type="validation_error",
            )
        if count > 1 and not p.replace_all:
            return ToolResult(
                content=(
                    f"old_string matched {count} times in {p.path}; "
                    "provide more surrounding context or set replace_all=true"
                ),
                is_error=True,
                error_type="validation_error",
            )

        updated = (
            original.replace(old_norm, new_norm)
            if p.replace_all
            else original.replace(old_norm, new_norm, 1)
        )
        out_text = updated.replace("\n", newline) if newline != "\n" else updated
        encoded = out_text.encode("utf-8")
        if len(encoded) > _MAX_BYTES:
            return ToolResult(
                content=f"edited content too large: {len(encoded)} bytes (limit 1 MB)",
                is_error=True,
                error_type="validation_error",
            )

        if self._on_before_write is not None:
            self._on_before_write(path)
        path.write_bytes(encoded)
        replaced = count if p.replace_all else 1
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{p.path}",
                tofile=f"b/{p.path}",
                n=2,
            )
        )
        diff_text = "".join(diff_lines).rstrip("\n")
        content = f"edited {p.path} ({replaced} replacement(s))\n{diff_text}"
        if self._on_after_edit is not None:
            try:
                diag_feedback = await self._on_after_edit(path)
            except Exception as exc:
                logger.debug("on_after_edit callback failed for %s: %s", p.path, exc)
                diag_feedback = ""
            if diag_feedback:
                content = f"{content}\n\n{diag_feedback}"
        return ToolResult(content=content)
