from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionContext:
    run_id: str
    goal: str
    max_steps: int
    prefill_messages: list[dict[str, Any]] = field(default_factory=list)
    session_notes: str = ""
    global_context: str = ""
    project_context: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    step: int = 0
    status: str = "running"  # "running" | "success" | "failed"
    reason: str | None = None
    result: str = ""
    # 本次 run 过程中是否发生过上下文压缩，供 runner 决定覆写或追加 thread.jsonl
    compacted: bool = False
    # skill 或 subagent 角色可覆盖默认 system prompt
    system_prompt_override: str | None = None
    # 可按需通过 load_skill 加载的技能索引 (name, description)
    available_skills: list[tuple[str, str]] = field(default_factory=list)
    # 延迟加载的 MCP 服务工具数摘要 (server_name, deferred_count)，供提示使用 mcp_search_tools
    deferred_mcp_servers: list[tuple[str, int]] = field(default_factory=list)

    # 初始化消息历史，优先使用 session 完整回放内容
    def __post_init__(self) -> None:
        if self.prefill_messages:
            self.messages = [dict(m) for m in self.prefill_messages]
        elif not self.messages:
            self.messages.append({"role": "user", "content": self.goal})

    # 返回当前 run 的 system prompt；有 override 时跳过 base，直接注入记忆层
    def system_prompt(self, base: str) -> str:
        parts = [self.system_prompt_override if self.system_prompt_override else base]
        if self.global_context.strip():
            parts.append("\n\n## Global Context\n" + self.global_context.strip())
        if self.project_context.strip():
            parts.append("\n\n## Project Context\n" + self.project_context.strip())
        if self.session_notes.strip():
            parts.append(
                "\n\n## Session Notes\n"
                + self.session_notes.strip()
                + "\n\nRemember important durable facts by calling note_save."
            )
        if self.available_skills and not self.system_prompt_override:
            skill_lines = [
                f"- `{name}`: {desc}" if desc else f"- `{name}`"
                for name, desc in self.available_skills
            ]
            parts.append(
                "\n\n## Available Skills\n"
                "Call `load_skill(name)` to load full instructions when a skill fits the task:\n"
                + "\n".join(skill_lines)
            )
        if self.deferred_mcp_servers:
            srv_summary = ", ".join(
                f"`{srv}` ({count} tools)" for srv, count in self.deferred_mcp_servers
            )
            parts.append(
                "\n\n## Deferred MCP Tools\n"
                f"Additional MCP tools are available on demand across: {srv_summary}.\n"
                "Call `mcp_search_tools(query=...)` to search and activate needed MCP tools "
                "before calling them."
            )
        return "".join(parts)

    # 将 LLM 响应的 content blocks 追加为 assistant 消息
    def add_assistant_message(self, content: list[Any]) -> None:
        self.messages.append({"role": "assistant", "content": content})

    # 将工具调用结果追加为 user 消息；同一步的多个结果共享同一条消息
    def add_tool_result(
        self, tool_use_id: str, content: str, is_error: bool = False
    ) -> None:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
        }
        if is_error:
            block["is_error"] = True

        last = self.messages[-1] if self.messages else None
        if (
            last is not None
            and last["role"] == "user"
            and isinstance(last["content"], list)
            and last["content"]
            and all(b.get("type") == "tool_result" for b in last["content"])
        ):
            last["content"].append(block)
        else:
            self.messages.append({"role": "user", "content": [block]})

    # 返回 True 表示 loop 应停止（状态不再是 running）
    def is_done(self) -> bool:
        return self.status != "running"

    # 将 run 标记为成功
    def mark_success(self) -> None:
        self.status = "success"

    # 将 run 标记为失败并记录原因
    def mark_failed(self, reason: str) -> None:
        self.status = "failed"
        self.reason = reason
