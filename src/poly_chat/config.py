"""Settings, all from POLY_CHAT_* environment variables. Blank variables count as unset."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

from .tools import clean_search_url

DEFAULT_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    context: int = 65536                # tokens
    quantize: str = "Q4_K_M"            # what safetensors models are converted to
    engine_args: list[str] = field(default_factory=list)
    engine: str = "auto"                # auto, llama or mock
    data_dir: Path = Path("data")       # chats and attachments
    cache_dir: Path = Path("data/cache")  # downloaded and converted models
    models_dir: Path = Path("models")   # your own model files, for relative paths
    llama_dir: Optional[Path] = None    # where llama-server is; None: on the PATH
    python: str = sys.executable        # runs llama.cpp's converter, which needs torch and transformers
    hf_token: str = ""
    searxng_url: str = ""               # for web search; the one set on the settings page wins

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        def get(name: str, default: str = "") -> str:
            return (env.get(name) or "").strip() or default

        data = Path(get("POLY_CHAT_DATA_DIR", "data"))
        llama = get("POLY_CHAT_LLAMA_DIR")
        engine = get("POLY_CHAT_ENGINE", "auto").lower()
        if engine not in ("auto", "llama", "mock"):
            raise ValueError("POLY_CHAT_ENGINE must be auto, llama or mock")
        try:
            context = int(get("POLY_CHAT_CONTEXT", "65536"))
        except ValueError:
            raise ValueError("POLY_CHAT_CONTEXT must be a number of tokens, e.g. 65536") from None
        try:
            searxng = clean_search_url(get("POLY_CHAT_SEARXNG_URL"))
        except ValueError as e:
            raise ValueError(f"POLY_CHAT_SEARXNG_URL: {e}") from None
        return cls(
            model=get("POLY_CHAT_MODEL", DEFAULT_MODEL),
            context=context,
            quantize=get("POLY_CHAT_QUANTIZE", "Q4_K_M").upper(),
            # Windows paths in the arguments keep their backslashes.
            engine_args=shlex.split(get("POLY_CHAT_ENGINE_ARGS"), posix=os.name != "nt"),
            engine=engine,
            data_dir=data,
            cache_dir=Path(get("POLY_CHAT_CACHE_DIR") or data / "cache"),
            models_dir=Path(get("POLY_CHAT_MODELS_DIR", "models")),
            llama_dir=Path(llama) if llama else None,
            python=get("POLY_CHAT_PYTHON", sys.executable),
            hf_token=get("HF_TOKEN"),
            searxng_url=searxng,
        )

    def tool(self, name: str) -> Optional[str]:
        """The full path of one of llama.cpp's programs, or None."""
        return shutil.which(name, path=str(self.llama_dir) if self.llama_dir else None)

    @property
    def mock(self) -> bool:
        return self.engine == "mock" or (self.engine == "auto" and not self.tool("llama-server"))
