from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from kama_claude.core.mcp.client import McpServerUnavailableError, McpToolError
from kama_claude.core.mcp.tool import McpTool
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from kama_claude.core.mcp.server import McpServerManager

_TOKEN_SPLIT_RE = re.compile(r"[\s_\-./:]+")
_MAX_SEARCH_LIMIT = 20


# 提取 MCP 工具所属的服务名前缀
def _tool_server_name(tool: BaseTool) -> str:
    srv = getattr(tool, "server_name", None)
    if isinstance(srv, str) and srv:
        return srv
    if "__" in tool.name:
        return tool.name.split("__", 1)[0]
    return "mcp"


# 判断工具是否为 MCP 工具（兼容 McpTool 与测试替身对象）
def _is_mcp_tool(tool: BaseTool) -> bool:
    return isinstance(tool, McpTool) or isinstance(getattr(tool, "server_name", None), str)


# 汇总注册表中延迟 MCP 工具的各服务数量，按服务名排序供 system prompt 提示使用
def summarize_deferred_mcp(registry: ToolRegistry) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for tool in registry.deferred_tools():
        srv = _tool_server_name(tool)
        counts[srv] = counts.get(srv, 0) + 1
    return sorted(counts.items())


# 格式化工具输入参数摘要，标注必填参数（*）与可选参数
def _format_params_summary(schema: dict[str, object]) -> str:
    raw_props = schema.get("properties")
    if not isinstance(raw_props, dict) or not raw_props:
        return "(no parameters)"
    raw_req = schema.get("required")
    req_set: set[str] = (
        {str(r) for r in raw_req} if isinstance(raw_req, list) else set()
    )
    items: list[str] = []
    for prop_name in raw_props:
        name_str = str(prop_name)
        items.append(f"{name_str}*" if name_str in req_set else name_str)
    return ", ".join(items)


# 按关键词与服务名对单个 MCP 工具相关性打分（0 表示不匹配）
def _score_tool(
    tool: BaseTool,
    query_lower: str,
    tokens: list[str],
    server_filter: str,
) -> int:
    srv = _tool_server_name(tool).lower()
    if server_filter and srv != server_filter:
        return 0
    if not query_lower:
        return 10 if server_filter else 0

    full_name = tool.name.lower()
    short_name = full_name.split("__", 1)[1] if "__" in full_name else full_name
    desc = (tool.description or "").lower()

    raw_props = tool.input_schema.get("properties")
    prop_text = ""
    if isinstance(raw_props, dict):
        prop_parts: list[str] = []
        for pname, pspec in raw_props.items():
            prop_parts.append(str(pname).lower())
            if isinstance(pspec, dict) and pspec.get("description"):
                prop_parts.append(str(pspec["description"]).lower())
        prop_text = " ".join(prop_parts)

    score = 0
    if query_lower == full_name or query_lower == short_name:
        score += 100
    elif query_lower in full_name or query_lower in short_name:
        score += 45
    if query_lower in desc:
        score += 25
    if query_lower in srv:
        score += 20

    for tok in tokens:
        if not tok:
            continue
        if tok in short_name or tok in full_name:
            score += 20
        if tok in srv:
            score += 12
        if tok in desc:
            score += 10
        if prop_text and tok in prop_text:
            score += 8
    return score


class McpSearchToolsParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str = ""
    server: str = ""
    limit: int = 5
    activate: bool = True

    # 校验 limit 必须是 1..20 的整数（显式拒绝布尔值）
    @field_validator("limit", mode="before")
    @classmethod
    def _validate_limit(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("limit must be an integer")
        if not (1 <= value <= _MAX_SEARCH_LIMIT):
            raise ValueError(f"limit must be between 1 and {_MAX_SEARCH_LIMIT}")
        return value

    # 校验 activate 必须是严格布尔值，拒绝字符串/数字隐式转换
    @field_validator("activate", mode="before")
    @classmethod
    def _validate_activate(cls, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError("activate must be a boolean")
        return value


# 按需检索并动态解锁当前 run 注册表中的延迟 MCP 工具，消除 Static Tool Tax
class McpSearchToolsTool(BaseTool):
    idempotent = True
    read_only = False  # activate=True 会修改当前 run 的 ToolRegistry，须按顺序执行防同批竞态
    name = "mcp_search_tools"
    description = (
        "Search available deferred and active MCP tools by keyword or server name, "
        "and dynamically activate matching tools so they become callable in the next turn. "
        "Pass empty query and server to list available MCP servers and tool counts."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Search keywords matching tool name, description, server, or parameter names."
                ),
            },
            "server": {
                "type": "string",
                "description": "Optional MCP server name to filter results.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of tools to return/activate (1-20, default 5).",
            },
            "activate": {
                "type": "boolean",
                "description": (
                    "When true (default), activate matched deferred tools into the active "
                    "tool list. Set false to preview without activating."
                ),
            },
        },
    }
    params_model = McpSearchToolsParams

    # 绑定当前 run 的 ToolRegistry，仅检索并激活本 run 权限范围内的 MCP 工具
    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    # 执行 MCP 工具检索，按相关性排序并按需激活匹配的延迟工具
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = McpSearchToolsParams.model_validate(params)
        query_clean = p.query.strip()
        server_clean = p.server.strip()
        query_lower = query_clean.lower()
        server_lower = server_clean.lower()

        candidates: list[BaseTool] = list(self._registry.deferred_tools())
        seen: set[str] = {t.name for t in candidates}
        for active in self._registry.active_tools():
            if active.name not in seen and _is_mcp_tool(active):
                candidates.append(active)
                seen.add(active.name)

        if not candidates:
            return ToolResult(content="No MCP tools are available in this run.")

        if not query_lower and not server_lower:
            server_counts: dict[str, list[int]] = {}
            for t in candidates:
                srv = _tool_server_name(t)
                entry = server_counts.setdefault(srv, [0, 0])
                if self._registry.is_deferred(t.name):
                    entry[1] += 1
                else:
                    entry[0] += 1
            lines = ["Available MCP servers (use query or server parameter to search & activate):"]
            for srv in sorted(server_counts):
                act_cnt, def_cnt = server_counts[srv]
                lines.append(f"- {srv}: {act_cnt} active, {def_cnt} deferred")
            return ToolResult(content="\n".join(lines))

        tokens = [tok for tok in _TOKEN_SPLIT_RE.split(query_lower) if tok]
        scored: list[tuple[int, str, BaseTool]] = []
        for tool in candidates:
            sc = _score_tool(tool, query_lower, tokens, server_lower)
            if sc > 0:
                scored.append((sc, tool.name, tool))
        scored.sort(key=lambda item: (-item[0], item[1]))

        if not scored:
            avail_servers = sorted({_tool_server_name(t) for t in candidates})
            return ToolResult(
                content=(
                    f"No MCP tools matched query={query_clean!r}, server={server_clean!r}. "
                    f"Available servers: {', '.join(avail_servers)}."
                )
            )

        selected = [t for _, _, t in scored[: p.limit]]
        lines = [
            f"Found {len(scored)} matching MCP tool(s) (showing {len(selected)}):"
        ]
        newly_activated = 0
        for tool in selected:
            was_deferred = self._registry.is_deferred(tool.name)
            if was_deferred and p.activate:
                self._registry.activate(tool.name)
                status = "activated"
                newly_activated += 1
            elif was_deferred:
                status = "deferred"
            else:
                status = "active"
            desc_lines = (tool.description or "").splitlines()
            first_desc = desc_lines[0].strip() if desc_lines else ""
            if len(first_desc) > 160:
                first_desc = first_desc[:157] + "..."
            param_summary = _format_params_summary(tool.input_schema)
            lines.append(f"- {tool.name} [{status}]: {first_desc}")
            lines.append(f"  params: {param_summary}")

        remaining = len(self._registry.deferred_tools())
        if newly_activated:
            lines.append(
                f"Activated {newly_activated} tool(s); their full schemas are now available "
                f"to call. ({remaining} deferred tool(s) remaining.)"
            )
        else:
            lines.append(f"({remaining} deferred tool(s) remaining.)")
        return ToolResult(content="\n".join(lines))


class McpReadResourceParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    server: str = ""
    uri: str = ""


# 列出或读取已连接 MCP server 暴露的资源内容（留空 uri 时列出资源目录）
class McpReadResourceTool(BaseTool):
    idempotent = False  # 传输层重试已由 McpClient 内部统一处理，避免与 invoke_tool 双重重试
    read_only = False
    name = "mcp_read_resource"
    description = (
        "List available MCP resources (when uri is empty) or read a specific MCP resource "
        "by server name and URI."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "server": {
                "type": "string",
                "description": "MCP server name hosting the resource.",
            },
            "uri": {
                "type": "string",
                "description": "Resource URI to read. Leave empty to list available resources.",
            },
        },
    }
    params_model = McpReadResourceParams

    # 绑定 McpServerManager 以便访问已连接客户端与资源目录
    def __init__(self, manager: McpServerManager) -> None:
        self._manager = manager

    # 列出 MCP 资源或读取指定 URI 的资源内容
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = McpReadResourceParams.model_validate(params)
        server = p.server.strip()
        uri = p.uri.strip()

        if not uri:
            items = self._manager.get_resources(server)
            if not items:
                return ToolResult(
                    content=(
                        f"No MCP resources found for server={server!r}."
                        if server
                        else "No MCP resources discovered."
                    )
                )
            lines = ["Available MCP resources:"]
            for srv, res in items:
                meta = f" ({res.mime_type})" if res.mime_type else ""
                desc = f" — {res.description}" if res.description else ""
                lines.append(f"- [{srv}] {res.uri}{meta}: {res.name}{desc}")
            return ToolResult(content="\n".join(lines))

        target_server = server
        if not target_server:
            matches = [srv for srv, res in self._manager.get_resources() if res.uri == uri]
            unique = sorted(set(matches))
            if len(unique) == 1:
                target_server = unique[0]
            else:
                return ToolResult(
                    content=(
                        "Parameter 'server' is required to disambiguate MCP resource URI "
                        f"{uri!r}."
                    ),
                    is_error=True,
                    error_type="validation_error",
                )

        client = self._manager.get_client(target_server)
        if client is None:
            return ToolResult(
                content=f"Unknown MCP server: {target_server!r}",
                is_error=True,
                error_type="not_found",
            )
        try:
            content = await client.read_resource(uri)
            return ToolResult(content=content)
        except (McpServerUnavailableError, McpToolError, Exception) as exc:
            return ToolResult(
                content=f"mcp_read_resource '{target_server}:{uri}' error: {exc}",
                is_error=True,
                error_type="runtime_error",
            )


class McpGetPromptParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    server: str = ""
    name: str = ""
    arguments: dict[str, str] = Field(default_factory=dict)


# 列出或获取已连接 MCP server 暴露的 Prompt 模板内容（留空 name 时列出模板目录）
class McpGetPromptTool(BaseTool):
    idempotent = False  # 传输层重试已由 McpClient 内部统一处理，避免与 invoke_tool 双重重试
    read_only = False
    name = "mcp_get_prompt"
    description = (
        "List available MCP prompts (when name is empty) or render a specific MCP prompt "
        "by server name, prompt name, and optional string arguments."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "server": {
                "type": "string",
                "description": "MCP server name hosting the prompt.",
            },
            "name": {
                "type": "string",
                "description": "Prompt name to fetch. Leave empty to list available prompts.",
            },
            "arguments": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Optional key-value string arguments for the prompt template.",
            },
        },
    }
    params_model = McpGetPromptParams

    # 绑定 McpServerManager 以便查询与渲染 MCP Prompt
    def __init__(self, manager: McpServerManager) -> None:
        self._manager = manager

    # 列出 MCP Prompt 目录或拉取指定 Prompt 渲染内容
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = McpGetPromptParams.model_validate(params)
        server = p.server.strip()
        prompt_name = p.name.strip()

        if not prompt_name:
            items = self._manager.get_prompts(server)
            if not items:
                return ToolResult(
                    content=(
                        f"No MCP prompts found for server={server!r}."
                        if server
                        else "No MCP prompts discovered."
                    )
                )
            lines = ["Available MCP prompts:"]
            for srv, pr in items:
                arg_names = [str(a.get("name", "")) for a in pr.arguments if a.get("name")]
                args_str = f" (args: {', '.join(arg_names)})" if arg_names else ""
                desc = f" — {pr.description}" if pr.description else ""
                lines.append(f"- [{srv}] {pr.name}{args_str}{desc}")
            return ToolResult(content="\n".join(lines))

        target_server = server
        if not target_server:
            matches = [
                srv for srv, pr in self._manager.get_prompts() if pr.name == prompt_name
            ]
            unique = sorted(set(matches))
            if len(unique) == 1:
                target_server = unique[0]
            else:
                return ToolResult(
                    content=(
                        "Parameter 'server' is required to disambiguate MCP prompt "
                        f"{prompt_name!r}."
                    ),
                    is_error=True,
                    error_type="validation_error",
                )

        client = self._manager.get_client(target_server)
        if client is None:
            return ToolResult(
                content=f"Unknown MCP server: {target_server!r}",
                is_error=True,
                error_type="not_found",
            )
        try:
            content = await client.get_prompt(prompt_name, p.arguments or None)
            return ToolResult(content=content)
        except (McpServerUnavailableError, McpToolError, Exception) as exc:
            return ToolResult(
                content=f"mcp_get_prompt '{target_server}:{prompt_name}' error: {exc}",
                is_error=True,
                error_type="runtime_error",
            )
