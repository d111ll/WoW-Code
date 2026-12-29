from __future__ import annotations

from typing import Any

ACP_PROTOCOL_VERSION = 1

# 标准 JSON-RPC 2.0 与 ACP 错误码
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_SESSION_BUSY = -32012

_ALLOWED_DECISIONS: frozenset[str] = frozenset(
    {"allow_once", "always_allow", "deny_once", "always_deny"}
)

_TOOL_KIND_MAP: dict[str, str] = {
    "read_file": "read",
    "list_dir": "search",
    "grep_search": "search",
    "glob_files": "search",
    "load_skill": "read",
    "mcp_search_tools": "search",
    "mcp_read_resource": "read",
    "mcp_get_prompt": "read",
    "go_to_definition": "search",
    "find_references": "search",
    "get_diagnostics": "read",
    "repo_map": "search",
    "edit_file": "edit",
    "write_file": "edit",
    "bash": "execute",
    "task_create": "think",
    "task_update": "think",
    "task_list": "read",
    "task_get": "read",
    "note_save": "edit",
    "spawn_agent": "other",
    "agent_result": "read",
    "wait_agents": "other",
}


# 根据 KamaClaude 工具名称映射为 ACP 标准 tool_call kind（read/edit/search/execute/think/other）
def classify_tool_kind(tool_name: str) -> str:
    return _TOOL_KIND_MAP.get(tool_name, "other")


# 从 ACP session/prompt 的 prompt 内容块列表（或纯字符串）提取发送给 KamaClaude 的文本内容
def extract_acp_prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if not isinstance(prompt, list):
        raise ValueError("prompt must be a list of content blocks or a string")
    parts: list[str] = []
    for block in prompt:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
        elif btype == "resource":
            res = block.get("resource")
            if isinstance(res, dict):
                uri = str(res.get("uri", ""))
                text = res.get("text")
                if isinstance(text, str):
                    parts.append(f"[resource: {uri}]\n{text}")
                elif uri:
                    parts.append(f"[resource: {uri}]")
        elif btype == "resource_link":
            uri = str(block.get("uri", ""))
            name = str(block.get("name", ""))
            label = f"{name} ({uri})" if name and uri else (name or uri)
            if label:
                parts.append(f"[resource_link: {label}]")
    return "\n".join(parts)


# 构造 ACP session/request_permission 的标准审批选项列表
def build_acp_permission_options() -> list[dict[str, str]]:
    return [
        {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
        {"optionId": "always_allow", "name": "Always allow", "kind": "allow_always"},
        {"optionId": "deny_once", "name": "Reject once", "kind": "reject_once"},
        {"optionId": "always_deny", "name": "Always reject", "kind": "reject_always"},
    ]


# 将 ACP 权限审批响应映射为 KamaClaude 决策（未知或取消一律 fail-closed 为 deny_once）
def map_acp_permission_outcome(response_result: Any) -> str:
    if not isinstance(response_result, dict):
        return "deny_once"
    if "outcome" in response_result:
        outcome = response_result.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("outcome") != "selected":
            return "deny_once"
        opt_id = outcome.get("optionId")
        if isinstance(opt_id, str) and opt_id in _ALLOWED_DECISIONS:
            return opt_id
        return "deny_once"
    # 仅在未携带 outcome 键时兼容直接返回顶层 optionId 的精简客户端形态
    opt_id = response_result.get("optionId")
    if isinstance(opt_id, str) and opt_id in _ALLOWED_DECISIONS:
        return opt_id
    return "deny_once"


# 将单条 KamaClaude 守护进程事件转换为 ACP session/update 的 update 载荷；无需透传时返回 None
def translate_kama_event_to_acp(event: dict[str, Any]) -> dict[str, Any] | None:
    etype = event.get("type")
    if etype == "llm.token":
        token = event.get("token")
        if not isinstance(token, str) or not token:
            return None
        return {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": token},
        }
    if etype == "tool.call_started":
        tool_use_id = str(event.get("tool_use_id", ""))
        tool_name = str(event.get("tool_name", ""))
        params = event.get("params")
        raw_input = dict(params) if isinstance(params, dict) else {}
        return {
            "sessionUpdate": "tool_call",
            "toolCallId": tool_use_id,
            "title": tool_name or "tool",
            "kind": classify_tool_kind(tool_name),
            "status": "in_progress",
            "rawInput": raw_input,
        }
    if etype == "tool.call_finished":
        tool_use_id = str(event.get("tool_use_id", ""))
        output = str(event.get("output", ""))
        return {
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_use_id,
            "status": "completed",
            "content": [
                {"type": "content", "content": {"type": "text", "text": output}}
            ],
            "rawOutput": {"output": output, "elapsed_ms": event.get("elapsed_ms", 0)},
        }
    if etype == "tool.call_failed":
        tool_use_id = str(event.get("tool_use_id", ""))
        err_cls = str(event.get("error_class", "runtime_error"))
        err_msg = str(event.get("error_message", ""))
        text = f"[{err_cls}] {err_msg}".strip()
        return {
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_use_id,
            "status": "failed",
            "content": [
                {"type": "content", "content": {"type": "text", "text": text}}
            ],
            "rawOutput": {
                "error_class": err_cls,
                "error_message": err_msg,
                "attempt": event.get("attempt", 1),
            },
        }
    if etype == "subagent.started":
        desc = str(event.get("description", ""))
        rid = str(event.get("run_id", ""))
        return {
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "text", "text": f"[subagent started {rid[:8]}]: {desc}\n"},
        }
    if etype == "subagent.finished":
        status = str(event.get("status", ""))
        rid = str(event.get("run_id", ""))
        return {
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "text", "text": f"[subagent finished {rid[:8]}]: {status}\n"},
        }
    if etype == "context.compacted":
        orig = event.get("original_tokens", 0)
        summ = event.get("summary_tokens", 0)
        return {
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": f"[context compacted: {orig} -> {summ} tokens]\n",
            },
        }
    return None


# 将 KamaClaude 历史消息（Anthropic 格式）转换为回放用的 ACP session/update 列表
def translate_history_to_acp_updates(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str) and content:
                updates.append(
                    {
                        "sessionUpdate": "user_message_chunk",
                        "content": {"type": "text", "text": content},
                    }
                )
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "text" and isinstance(blk.get("text"), str):
                        updates.append(
                            {
                                "sessionUpdate": "user_message_chunk",
                                "content": {"type": "text", "text": blk["text"]},
                            }
                        )
                    elif blk.get("type") == "tool_result":
                        tid = str(blk.get("tool_use_id", ""))
                        is_err = blk.get("is_error") is True
                        out_text = str(blk.get("content", ""))
                        updates.append(
                            {
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": tid,
                                "status": "failed" if is_err else "completed",
                                "content": [
                                    {
                                        "type": "content",
                                        "content": {"type": "text", "text": out_text},
                                    }
                                ],
                            }
                        )
        elif role == "assistant":
            if isinstance(content, str) and content:
                updates.append(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": content},
                    }
                )
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text" and isinstance(blk.get("text"), str) and blk["text"]:
                        updates.append(
                            {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": blk["text"]},
                            }
                        )
                    elif (
                        btype == "thinking"
                        and isinstance(blk.get("thinking"), str)
                        and blk["thinking"]
                    ):
                        updates.append(
                            {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {"type": "text", "text": blk["thinking"]},
                            }
                        )
                    elif btype == "tool_use":
                        tid = str(blk.get("id", ""))
                        tname = str(blk.get("name", ""))
                        inp = blk.get("input")
                        updates.append(
                            {
                                "sessionUpdate": "tool_call",
                                "toolCallId": tid,
                                "title": tname or "tool",
                                "kind": classify_tool_kind(tname),
                                "status": "in_progress",
                                "rawInput": dict(inp) if isinstance(inp, dict) else {},
                            }
                        )
    return updates
