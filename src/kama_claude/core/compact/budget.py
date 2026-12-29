from __future__ import annotations

import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import Any

TOOL_RESULT_LIMIT = 8_000
TOOL_RESULT_KEEP = 4_000
OBS_MASK_KEEP_RECENT = 3
OBS_MASK_THRESHOLD = 1_500
OBS_MASK_PREVIEW_CHARS = 240

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
log = logging.getLogger(__name__)


# 将 tool_use_id 规范化为安全文件名（附加内容短哈希避免碰撞与路径穿越）
def _artifact_filename(tool_use_id: str, text: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", tool_use_id).strip("._")[:64] or "obs"
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{cleaned}_{digest}.txt"


# 将超长工具原始输出幂等落盘到 artifacts 目录，失败时清理临时文件并返回 None
def _offload_artifact(artifacts_dir: Path, tool_use_id: str, text: str) -> Path | None:
    tmp: Path | None = None
    try:
        root = artifacts_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        dest = (root / _artifact_filename(tool_use_id, text)).resolve()
        if not dest.is_relative_to(root):
            return None
        if not dest.exists():
            tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(text, encoding="utf-8", errors="replace")
            tmp.replace(dest)
            tmp = None
        return dest
    except (OSError, RuntimeError, ValueError) as exc:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        log.warning("failed to offload observation artifact tool_use_id=%s: %s", tool_use_id, exc)
        return None


# 返回所有包含至少一个 tool_result 块的 user 消息索引列表
def tool_result_turn_indices(messages: list[dict[str, Any]]) -> list[int]:
    indices: list[int] = []
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            indices.append(idx)
    return indices


# 对较早轮次的超长 tool_result 做运行期 Observation Masking（可选落盘原文），不修改入参列表
def mask_old_observations(
    messages: list[dict[str, Any]],
    *,
    keep_recent_turns: int = OBS_MASK_KEEP_RECENT,
    mask_threshold: int = OBS_MASK_THRESHOLD,
    preview_chars: int = OBS_MASK_PREVIEW_CHARS,
    artifacts_dir: Path | None = None,
    mask_upto_index: int | None = None,
) -> list[dict[str, Any]]:
    if mask_threshold <= 0:
        return messages
    if mask_upto_index is None:
        if keep_recent_turns <= 0:
            return messages
        tr_indices = tool_result_turn_indices(messages)
        if len(tr_indices) <= keep_recent_turns:
            return messages
        cutoff = tr_indices[-keep_recent_turns]
    else:
        cutoff = mask_upto_index
        if cutoff <= 0:
            return messages

    effective_preview = max(0, min(preview_chars, mask_threshold))
    result: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx >= cutoff or msg.get("role") != "user":
            result.append(msg)
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            result.append(msg)
            continue
        changed = False
        new_blocks: list[Any] = []
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), str)
                and len(block["content"]) > mask_threshold
            ):
                original = block["content"]
                tool_use_id = str(block.get("tool_use_id") or "")
                saved_path = (
                    _offload_artifact(artifacts_dir, tool_use_id, original)
                    if artifacts_dir is not None
                    else None
                )
                saved_note = f" saved to {saved_path.name};" if saved_path is not None else ""
                preview = original[:effective_preview].rstrip()
                masked_text = (
                    f"[Observation masked: {len(original)} chars;{saved_note} "
                    f"re-run the tool if full output is needed]\n"
                    f"Preview:\n{preview}"
                )
                copied = dict(block)
                copied["content"] = masked_text
                new_blocks.append(copied)
                changed = True
            else:
                new_blocks.append(block)
        result.append({**msg, "content": new_blocks} if changed else msg)
    return result


# 对消息列表中超长的 tool_result 内容做内存截断，返回处理后的新列表
def truncate_tool_results(
    messages: list[dict[str, Any]],
    limit: int = TOOL_RESULT_LIMIT,
    keep: int = TOOL_RESULT_KEEP,
) -> list[dict[str, Any]]:
    effective_keep = min(keep, limit)
    result = []
    for msg in messages:
        if msg.get("role") != "user":
            result.append(msg)
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            result.append(msg)
            continue
        new_blocks = []
        for block in content:
            if block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                text = block["content"]
                if len(text) > limit:
                    omitted = len(text) - effective_keep
                    block = dict(block)
                    block["content"] = (
                        text[:effective_keep]
                        + f"\n[... {omitted} chars omitted. Full output in run events.]"
                    )
            new_blocks.append(block)
        result.append({**msg, "content": new_blocks})
    return result
