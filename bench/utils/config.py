from __future__ import annotations
from typing import Optional, Dict, List
from pydantic import BaseModel, Field, field_validator
import yaml
from pathlib import Path

class ModelCfg(BaseModel):
    base_url: str
    name: str
    api_key: Optional[str] = None
    request_timeout_s: int = 60
    headers: Dict[str, str] = Field(default_factory=dict)

class GenCfg(BaseModel):
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 256
    stop: List[str] = Field(default_factory=list)
    logprobs: bool = False

class RunCfg(BaseModel):
    concurrency: int = 4
    qps: int = 2
    seed: int = 42

class OutputCfg(BaseModel):
    artifact_dir: str = "artifacts"
    db_url: Optional[str] = None

class Config(BaseModel):
    model: ModelCfg
    gen: GenCfg = GenCfg()
    run: RunCfg = RunCfg()
    output: OutputCfg = OutputCfg()

    @field_validator("output")
    @classmethod
    def _ensure_artifacts(cls, v: OutputCfg) -> OutputCfg:
        Path(v.artifact_dir).mkdir(parents=True, exist_ok=True)
        return v

def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config.model_validate(data)
