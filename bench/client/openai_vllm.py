from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Tuple
from openai import AsyncOpenAI
import httpx

class VLLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        request_timeout_s: int = 60,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        # vLLM ignores key value; ensure non-empty string for SDK
        key = api_key or "sk-placeholder"
        self.model = model
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=key,
            timeout=request_timeout_s,
            default_headers=headers or {},
            http_client=httpx.AsyncClient(timeout=request_timeout_s),
        )

    async def chat_once(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 256,
        stop: Optional[List[str]] = None,
        logprobs: bool = False,
    ) -> Tuple[str, Dict[str, Any], float]:
        t0 = time.perf_counter()
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop or None,
            logprobs=logprobs or None,   # vLLM supports logprobs in recent builds
        )
        dt = time.perf_counter() - t0
        text = resp.choices[0].message.content or ""
        usage = resp.usage.model_dump() if hasattr(resp, "usage") else {}
        return text, usage, dt

    async def health_check(self) -> Dict[str, Any]:
        prompt = [{"role": "user", "content": "Reply with: OK"}]
        text, usage, dt = await self.chat_once(
            messages=prompt, temperature=0.0, top_p=1.0, max_tokens=4
        )
        return {
            "ok": text.strip().upper().startswith("OK"),
            "latency_s": round(dt, 4),
            "tokens": usage or {},
            "preview": text.strip(),
        }
