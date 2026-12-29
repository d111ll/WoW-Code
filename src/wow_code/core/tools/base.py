from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    # "runtime_error" | "transient_error" | "command_failed" | "subagent_failed" |
    # "not_found" | "permission_error" | "validation_error" | "timeout" |
    # "schema_error" | "permission_denied" | "rate_limited" | "hook_blocked"
    error_type: str | None = None


class BaseTool(ABC):
    name: str
    description: str
    input_schema: dict[str, object]
    params_model: ClassVar[type[BaseModel] | None] = None
    # 是否幂等：仅幂等工具允许在 runtime_error / transient_error 时自动重试
    idempotent: ClassVar[bool] = False
    # 是否只读：供 AgentLoop 并行调度只读工具使用
    read_only: ClassVar[bool] = False

    # 返回本次调用生效的超时秒数，工具可按自身参数覆写外层默认超时
    def effective_timeout(self, params: dict[str, object], default_timeout: float) -> float:
        return default_timeout

    # 执行工具调用，返回结果或错误
    @abstractmethod
    async def invoke(self, params: dict[str, object]) -> ToolResult: ...
