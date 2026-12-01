"""
JP BERT 모델 (ku-nlp/deberta-v2-large-japanese-char-wwm) 로드/관리 모듈.
글로벌 싱글턴으로 모델과 토크나이저를 보유하며, 한 번 로드하면 어디서든 가져올 수 있음.
"""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING, Optional

# AutoTokenizer·AutoModel 은 import 만으로 torch 를 끌어와 CPU(ONNX) 경로의 메모리를 크게 늘린다.
from transformers import BertJapaneseTokenizer

from hayakoe.constants import HF_REPO
from hayakoe.logging import logger


if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


# 합성은 24층 중 22번째 층 출력만 쓴다 (원본 SBV2 의 hidden_states[-3]).
_FEATURE_LAYER_COUNT = 22

_loaded_model: Optional[PreTrainedModel] = None
_loaded_tokenizer: Optional[BertJapaneseTokenizer] = None


def load_model(
    pretrained_model_name_or_path: Optional[str] = None,
    device: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> PreTrainedModel:
    global _loaded_model

    if _loaded_model is not None:
        return _loaded_model

    start_time = time.time()
    source = pretrained_model_name_or_path or HF_REPO
    kwargs: dict = {"cache_dir": cache_dir, "dtype": "float32"}
    if pretrained_model_name_or_path is None:
        kwargs["subfolder"] = "pytorch/bert/fp32"

    from transformers import DebertaV2Model
    from transformers.utils import logging as transformers_logging

    # 체크포인트의 MLM head 를 버리는 건 의도된 동작이라 UNEXPECTED 키 보고를 숨긴다.
    previous_verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_error()
    try:
        _loaded_model = DebertaV2Model.from_pretrained(source, **kwargs)
    finally:
        transformers_logging.set_verbosity(previous_verbosity)
    _loaded_model.encoder.layer = _loaded_model.encoder.layer[:_FEATURE_LAYER_COUNT]
    _loaded_model.config.num_hidden_layers = _FEATURE_LAYER_COUNT

    if device:
        _loaded_model.to(device)

    logger.info(
        f"Loaded JP BERT model from {source} ({time.time() - start_time:.2f}s)"
    )
    return _loaded_model


def load_tokenizer(
    pretrained_model_name_or_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> BertJapaneseTokenizer:
    global _loaded_tokenizer

    if _loaded_tokenizer is not None:
        return _loaded_tokenizer

    source = pretrained_model_name_or_path or HF_REPO
    kwargs: dict = {"cache_dir": cache_dir}
    if pretrained_model_name_or_path is None:
        kwargs["subfolder"] = "bert/tokenizer"

    _loaded_tokenizer = BertJapaneseTokenizer.from_pretrained(source, **kwargs)
    logger.info(f"Loaded JP BERT tokenizer from {source}")
    return _loaded_tokenizer


def transfer_model(device: str) -> None:
    if _loaded_model is None:
        raise ValueError("JP BERT model is not loaded.")

    current_device = _loaded_model.device
    if current_device == resolve_device(device):
        return

    _loaded_model.to(device)  # type: ignore
    logger.info(f"Transferred JP BERT model from {current_device} to {device}")


def model_device() -> "torch.device":
    if _loaded_model is None:
        raise ValueError("JP BERT model is not loaded.")
    return _loaded_model.device


def resolve_device(device: str) -> "torch.device":
    """``"cuda"`` 처럼 번호 없는 장치를 현재 GPU 번호로 채워 비교할 수 있게 한다."""
    import torch

    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def compile_model() -> None:
    """글로벌 BERT 모델에 torch.compile을 적용한다.

    이미 compile 된 모델에 다시 호출해도 중첩 래핑이 쌓이지 않는다.
    """
    global _loaded_model

    if _loaded_model is None:
        raise ValueError("JP BERT model is not loaded.")

    import torch

    # OptimizedModule 이면 이미 compile 된 상태 — 다시 감싸면 forward 경로가
    # torch.compile(torch.compile(model)) 이 되어 추론이 깨질 수 있다.
    if isinstance(_loaded_model, torch._dynamo.OptimizedModule):
        return

    _loaded_model = torch.compile(_loaded_model, mode="default")
    logger.info("Applied torch.compile to JP BERT model")


def is_model_loaded() -> bool:
    return _loaded_model is not None


def is_tokenizer_loaded() -> bool:
    return _loaded_tokenizer is not None


def unload_model() -> None:
    global _loaded_model

    import torch

    if _loaded_model is not None:
        del _loaded_model
        _loaded_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("Unloaded JP BERT model")


def unload_tokenizer() -> None:
    global _loaded_tokenizer

    if _loaded_tokenizer is not None:
        del _loaded_tokenizer
        _loaded_tokenizer = None
        gc.collect()
        logger.info("Unloaded JP BERT tokenizer")
