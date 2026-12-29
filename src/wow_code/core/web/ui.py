from __future__ import annotations

from pathlib import Path

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


# 加载自包含的本地 Web Trace Explorer 单页 HTML（纯 DOM API 渲染，无外部 CDN、防 XSS）
def render_dashboard_html() -> str:
    return _DASHBOARD_PATH.read_text(encoding="utf-8")
