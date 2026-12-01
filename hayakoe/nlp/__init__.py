from __future__ import annotations

from typing import TYPE_CHECKING

from hayakoe.constants import Languages
from hayakoe.nlp.symbols import (
    LANGUAGE_ID_MAP,
    LANGUAGE_TONE_START_MAP,
    SYMBOLS,
)


if TYPE_CHECKING:
    import torch


__symbol_to_id = {s: i for i, s in enumerate(SYMBOLS)}


def extract_bert_feature(
    text: str,
    word2ph: list[int],
    language: Languages,
    device: str,
) -> torch.Tensor:
    if language != Languages.JP:
        raise ValueError(f"Only JP is supported, got: {language}")

    from hayakoe.nlp.japanese.bert_feature import extract_bert_feature

    return extract_bert_feature(text, word2ph, device)


def clean_text(
    text: str,
    language: Languages,
    use_jp_extra: bool = True,
    raise_yomi_error: bool = False,
) -> tuple[str, list[str], list[int], list[int]]:
    if language != Languages.JP:
        raise ValueError(f"Only JP is supported, got: {language}")

    from hayakoe.nlp.japanese.g2p import g2p
    from hayakoe.nlp.japanese.normalizer import normalize_text

    norm_text = normalize_text(text)
    phones, tones, word2ph = g2p(norm_text, use_jp_extra, raise_yomi_error)

    return norm_text, phones, tones, word2ph


def cleaned_text_to_sequence(
    cleaned_phones: list[str], tones: list[int], language: Languages
) -> tuple[list[int], list[int], list[int]]:
    phones = [__symbol_to_id[symbol] for symbol in cleaned_phones]
    tone_start = LANGUAGE_TONE_START_MAP[language]
    tones = [i + tone_start for i in tones]
    lang_id = LANGUAGE_ID_MAP[language]
    lang_ids = [lang_id for i in phones]

    return phones, tones, lang_ids
