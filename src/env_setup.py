"""프로젝트 공통 환경 변수 및 캐시 경로(E 드라이브) 설정 모듈."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"


def setup_env() -> Path:
    """Hugging Face, PyTorch, pip 캐시 경로를 프로젝트 내부(E 드라이브)로 고정한다."""
    hf_home = CACHE_DIR / "huggingface"
    torch_home = CACHE_DIR / "torch"
    pip_cache = CACHE_DIR / "pip"

    for path in (hf_home, hf_home / "datasets", hf_home / "hub", torch_home, pip_cache):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("PIP_CACHE_DIR", str(pip_cache))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return PROJECT_ROOT
