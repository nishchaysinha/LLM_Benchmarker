from __future__ import annotations
import asyncio
import typer
from rich.console import Console
from bench.utils.config import load_config
from bench.client.openai_vllm import VLLMClient
from bench.utils.logging import setup_logging, kv_table

app = typer.Typer(no_args_is_help=True, add_completion=False)
_console = Console()

@app.command(help="Ping the vLLM OpenAI endpoint using config.")
def health(
    config: str = typer.Option(..., "--config", "-c", help="Path to YAML config"),
):
    setup_logging()
    cfg = load_config(config)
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
        if not result["ok"]:
            raise SystemExit(2)

    asyncio.run(_run())

# allow: python -m bench.runner.cli health -c ...
if __name__ == "__main__":
    app(prog_name="bench")
