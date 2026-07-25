"""通常処理でHugging Face外部通信を抑止する補助。"""

import os
from collections.abc import Iterator
from contextlib import contextmanager

OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


@contextmanager
def temporary_huggingface_offline() -> Iterator[None]:
    """呼び出し範囲だけHugging Face系ライブラリをofflineへ寄せる。"""
    previous = {key: os.environ.get(key) for key in OFFLINE_ENVIRONMENT}
    os.environ.update(OFFLINE_ENVIRONMENT)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
