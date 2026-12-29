from __future__ import annotations

import logging
import os

from kama_claude.core.config import McpServerConfig
from kama_claude.core.mcp.client import (
    McpClient,
    McpPromptDef,
    McpResourceDef,
)
from kama_claude.core.mcp.tool import McpTool
from kama_claude.core.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


# 管理所有 MCP server 连接的生命周期：启动、工具/资源/提示发现、注册与关闭
class McpServerManager:
    # 初始化 MCP 服务管理器状态容器
    def __init__(self) -> None:
        self._clients: dict[str, McpClient] = {}
        self._configs: dict[str, McpServerConfig] = {}
        self._tools: list[McpTool] = []
        self._resources: dict[str, list[McpResourceDef]] = {}
        self._prompts: dict[str, list[McpPromptDef]] = {}

    # 依次连接每个 MCP server，发现工具/资源/提示后原子提交缓存；失败时自动关闭新建连接防止泄漏
    async def start_all(self, servers: list[McpServerConfig]) -> None:
        for cfg in servers:
            client: McpClient | None = None
            try:
                old_client = self._clients.pop(cfg.name, None)
                if old_client is not None:
                    self._configs.pop(cfg.name, None)
                    self._tools = [t for t in self._tools if t.server_name != cfg.name]
                    self._resources.pop(cfg.name, None)
                    self._prompts.pop(cfg.name, None)
                    await old_client.close()

                client = await self._connect(cfg)
                tool_defs = await client.list_tools()
                new_tools = [McpTool(client, cfg.name, td) for td in tool_defs]

                caps = client.server_capabilities
                res_list: list[McpResourceDef] | None = None
                if isinstance(caps.get("resources"), dict):
                    try:
                        res_list = await client.list_resources()
                    except Exception:
                        log.debug(
                            "mcp: server '%s' failed to list resources", cfg.name, exc_info=True
                        )
                        res_list = []

                prompt_list: list[McpPromptDef] | None = None
                if isinstance(caps.get("prompts"), dict):
                    try:
                        prompt_list = await client.list_prompts()
                    except Exception:
                        log.debug(
                            "mcp: server '%s' failed to list prompts", cfg.name, exc_info=True
                        )
                        prompt_list = []

                self._tools.extend(new_tools)
                if res_list is not None:
                    self._resources[cfg.name] = res_list
                if prompt_list is not None:
                    self._prompts[cfg.name] = prompt_list
                self._clients[cfg.name] = client
                self._configs[cfg.name] = cfg
                log.info(
                    "mcp: server '%s' (%s) connected, %d tool(s), %d resource(s), %d prompt(s)",
                    cfg.name,
                    cfg.transport,
                    len(new_tools),
                    len(res_list) if res_list is not None else 0,
                    len(prompt_list) if prompt_list is not None else 0,
                )
            except BaseException as exc:
                if client is not None:
                    try:
                        await client.close()
                    except Exception:
                        log.debug(
                            "mcp: cleanup close failed for server '%s'", cfg.name, exc_info=True
                        )
                if not isinstance(exc, Exception):
                    raise
                log.exception("mcp: server '%s' failed to start, skipping", cfg.name)

    # 将所有已发现的 MCP 工具注册到指定 registry，支持延迟加载模式
    def register_tools(self, registry: ToolRegistry, *, deferred: bool = False) -> None:
        for tool in self._tools:
            registry.register(tool, deferred=deferred)

    # 返回已发现的 MCP 工具列表（用于 runner 每次 run 时注入新 registry）
    def get_tools(self) -> list[McpTool]:
        return list(self._tools)

    # 按服务名返回对应已连接的 McpClient，不存在时返回 None
    def get_client(self, server_name: str) -> McpClient | None:
        return self._clients.get(server_name)

    # 返回所有已连接 MCP server 名称列表
    def server_names(self) -> list[str]:
        return list(self._clients.keys())

    # 判断是否存在至少一个声明或暴露了 resources 能力的 MCP server
    def has_resources(self) -> bool:
        return bool(self._resources)

    # 判断是否存在至少一个声明或暴露了 prompts 能力的 MCP server
    def has_prompts(self) -> bool:
        return bool(self._prompts)

    # 返回已发现的资源列表（可按 server_name 过滤）
    def get_resources(self, server_name: str = "") -> list[tuple[str, McpResourceDef]]:
        result: list[tuple[str, McpResourceDef]] = []
        for srv, items in self._resources.items():
            if server_name and srv != server_name:
                continue
            for item in items:
                result.append((srv, item))
        return result

    # 返回已发现的 Prompt 模板列表（可按 server_name 过滤）
    def get_prompts(self, server_name: str = "") -> list[tuple[str, McpPromptDef]]:
        result: list[tuple[str, McpPromptDef]] = []
        for srv, items in self._prompts.items():
            if server_name and srv != server_name:
                continue
            for item in items:
                result.append((srv, item))
        return result

    # 关闭所有 MCP 连接、清理缓存状态并终止 stdio 子进程
    async def stop_all(self) -> None:
        for name, client in list(self._clients.items()):
            try:
                await client.close()
                log.info("mcp: server '%s' closed", name)
            except Exception:
                log.warning("mcp: error closing server '%s'", name)
        self._clients.clear()
        self._configs.clear()
        self._tools.clear()
        self._resources.clear()
        self._prompts.clear()

    # 根据 transport 类型组装鉴权头并建立 MCP 客户端连接
    async def _connect(self, cfg: McpServerConfig) -> McpClient:
        client = McpClient(
            request_timeout=cfg.timeout_s,
            max_reconnects=cfg.max_reconnects,
        )
        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(f"mcp server '{cfg.name}': stdio transport requires 'command'")
            await client.connect_stdio(cfg.command, cfg.args, cfg.env or None)
        elif cfg.transport == "tcp":
            await client.connect_tcp(cfg.host, cfg.port)
        elif cfg.transport == "streamable_http":
            if not cfg.url:
                raise ValueError(
                    f"mcp server '{cfg.name}': streamable_http transport requires 'url'"
                )
            headers = dict(cfg.headers)
            if cfg.auth_token_env:
                has_auth = any(k.lower() == "authorization" for k in headers)
                if not has_auth:
                    token = os.environ.get(cfg.auth_token_env, "").strip()
                    if not token:
                        log.warning(
                            "mcp: server '%s' auth_token_env '%s' is unset or empty",
                            cfg.name,
                            cfg.auth_token_env,
                        )
                    elif any(ch in token for ch in ("\r", "\n", "\x00")):
                        raise ValueError(
                            f"mcp server '{cfg.name}': auth token in env "
                            f"'{cfg.auth_token_env}' contains control characters"
                        )
                    else:
                        headers["Authorization"] = f"Bearer {token}"
            await client.connect_http(cfg.url, headers=headers)
        else:
            raise ValueError(f"mcp server '{cfg.name}': unknown transport '{cfg.transport}'")
        return client
