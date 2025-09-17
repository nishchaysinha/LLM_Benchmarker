from __future__ import annotations
import asyncio
from rich.console import Console
from bench.utils.config import load_config
from bench.client.openai_vllm import VLLMClient
from bench.utils.logging import setup_logging, kv_table

_console = Console()

def run(config_path: str) -> int:
    setup_logging()
    cfg = load_config(config_path)
    _console.rule("[bold]LLM Benchmark: Health Check")
    kv_table("Model Config", {
        "base_url": cfg.model.base_url,
        "model": cfg.model.name,
        "timeout_s": cfg.model.request_timeout_s
    })

    async def _run():
        client = VLLMClient(
            base_url=cfg.model.base_url,
            model=cfg.model.name,
            api_key=cfg.model.api_key,
            request_timeout_s=cfg.model.request_timeout_s,
            headers=cfg.model.headers,
        )
        result = await client.health_check()
        kv_table("Result", result)
        return 0 if result.get("ok") else 2

    return asyncio.run(_run())
