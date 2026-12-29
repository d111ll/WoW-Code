from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path

from kama_claude.core.config import KamaConfig
from kama_claude.core.web import DaemonRpcBackend, WebObservabilityServer


# 异步启动独立 Web 可观测控制台（默认复用 kama-core RPC，未运行时降级为离线 Trace 浏览）
async def _run_web_console(
    config: KamaConfig,
    *,
    host: str,
    port: int,
    trace_file: str | None,
    read_only: bool,
    no_daemon: bool,
) -> None:
    raw_trace = trace_file if trace_file else config.trace.file
    trace_path = Path(raw_trace).expanduser()
    backend: DaemonRpcBackend | None = None
    if not no_daemon:
        rpc_backend = DaemonRpcBackend(config.host, config.port)
        if await rpc_backend.connect():
            backend = rpc_backend
        else:
            await rpc_backend.close()

    server = WebObservabilityServer(
        host=host,
        port=port,
        trace_path=trace_path,
        backend=backend,
        read_only=read_only,
        auth_token=config.web.auth_token,
    )
    try:
        url = await server.start()
        mode_label = (
            "read-only"
            if server.read_only
            else (
                "interactive (daemon connected)"
                if backend is not None
                else "offline trace explorer"
            )
        )
        print(f"KamaClaude Web Trace Explorer listening on {url} [{mode_label}]", flush=True)
        print(f"Trace file: {trace_path}", flush=True)

        loop = asyncio.get_running_loop()
        shutdown = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, shutdown.set)
            except (NotImplementedError, ValueError):
                signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(shutdown.set))

        await shutdown.wait()
    finally:
        await server.stop()
        if backend is not None:
            await backend.close()


# CLI `kama web` 命令入口：校验端口并运行本地 Web 可观测控制台
def cmd_web(
    config: KamaConfig,
    *,
    host: str | None = None,
    port: int | None = None,
    trace_file: str | None = None,
    read_only: bool = False,
    no_daemon: bool = False,
) -> None:
    eff_host = (host or config.web.host).strip()
    eff_port = config.web.port if port is None else port
    if not (0 <= eff_port <= 65535):
        print(f"Invalid --port: {eff_port} (must be in 0..65535)", file=sys.stderr)
        sys.exit(2)
    eff_read_only = read_only or config.web.read_only
    try:
        asyncio.run(
            _run_web_console(
                config,
                host=eff_host,
                port=eff_port,
                trace_file=trace_file,
                read_only=eff_read_only,
                no_daemon=no_daemon,
            )
        )
    except KeyboardInterrupt:
        pass
