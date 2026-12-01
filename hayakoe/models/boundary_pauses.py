"""문장 경계 pause 계산 헬퍼 (torch-free).

CPU/ONNX 추론 경로와 PyTorch 추론 경로가 공유한다. duration predictor 가
내놓은 phoneme 별 frame 수를 문장 경계 무음 길이(초)로 변환하는 순수
numpy/python 로직만 담으며, torch / numba 에 의존하지 않는다. (이 함수들을
torch 를 top-level import 하는 ``infer.py`` 에 두면, torch 없는 CPU 환경에서
다중 문장 합성 시 ``ModuleNotFoundError: torch`` 로 크래시한다.)
"""

from __future__ import annotations

import re
from itertools import accumulate
from typing import Any

from numpy.typing import NDArray

from hayakoe.models.hyper_parameters import HyperParameters
from hayakoe.nlp.japanese.normalizer import normalize_text
from hayakoe.nlp.symbols import SYMBOLS


_BOUNDARY_PUNCT_IDS = frozenset(
    SYMBOLS.index(p) for p in (".", "!", "?") if p in SYMBOLS
)


_NORMALIZED_PUNCT_RUN_RE = re.compile(r"[.!?]+")
_NORMALIZED_ENDS_WITH_PUNCT_RE = re.compile(r"[.!?]['\-]*$")


def plan_boundary_pauses(sentences: list[str]) -> tuple[str, list[int], int]:
    """pause 예측에 넣을 텍스트와, 문장 경계마다 해당하는 종결부호 런 번호를 정한다.

    ``…`` 나 ``Ver.2`` 처럼 문장 중간에도 종결부호 런이 생기므로, 전체 텍스트의 런을
    순서대로 경계에 대응시키면 이후 경계가 한 칸씩 밀린다. 문장별로 런 개수를 세어
    각 문장의 마지막 런을 그 문장의 경계로 삼는다. 줄바꿈으로 나뉘어 종결부호가 없는
    문장에는 ``。`` 를 붙여 경계 런을 만든다 (경계가 없는 마지막 문장 제외).

    Returns:
        ``(예측용 텍스트, 경계별 런 번호, 전체 런 개수)``
    """
    texts = [
        sentence if _NORMALIZED_ENDS_WITH_PUNCT_RE.search(normalize_text(sentence))
        else sentence + "。"
        for sentence in sentences[:-1]
    ] + sentences[-1:]
    run_totals = list(accumulate(
        len(_NORMALIZED_PUNCT_RUN_RE.findall(normalize_text(text))) for text in texts
    ))
    return "".join(texts), [total - 1 for total in run_totals[:-1]], run_totals[-1]


def find_boundary_punct_positions(phone_list: list[int]) -> list[int]:
    """phoneme 시퀀스에서 문장 경계 구두점(. ! ?)의 위치를 반환한다.

    연속 종결부호(예: "!?")는 한 문장의 끝에 함께 놓이므로, 사이에 blank(0)만
    있는 연속 구두점 런은 마지막 위치 하나로 합친다. 그래야 위치 개수가 실제
    문장 경계 수와 맞아, 경계별 pause 가 올바른(런의 마지막) 부호에 매핑된다.
    """
    positions: list[int] = []
    for i, p in enumerate(phone_list):
        if p not in _BOUNDARY_PUNCT_IDS:
            continue
        if positions and all(phone_list[j] == 0 for j in range(positions[-1] + 1, i)):
            positions[-1] = i  # 사이가 blank뿐인 같은 런 → 마지막 위치로 갱신
        else:
            positions.append(i)
    return positions


def durations_to_boundary_pauses(
    durations: NDArray[Any],
    phone_list: list[int],
    boundary_runs: list[int],
    total_runs: int,
    hps: HyperParameters,
) -> list[float]:
    """예측된 phoneme별 frame 수를 문장 경계 pause 길이(초)로 변환한다.

    음소열의 런 개수가 :func:`plan_boundary_pauses` 의 계산과 다르면 경계를 믿을 수
    없으므로 빈 목록을 반환한다 (호출 측은 최소 pause 로 폴백).
    """
    punct_positions = find_boundary_punct_positions(phone_list)
    if not boundary_runs or len(punct_positions) != total_runs:
        return []

    hop_length = hps.data.hop_length
    sr = hps.data.sampling_rate

    pauses: list[float] = []
    for pos in (punct_positions[run] for run in boundary_runs):
        frames = float(durations[pos])
        if pos > 0 and phone_list[pos - 1] == 0:
            frames += float(durations[pos - 1])
        if pos + 1 < len(phone_list) and phone_list[pos + 1] == 0:
            frames += float(durations[pos + 1])
        pauses.append(frames * hop_length / sr)

    return pauses
