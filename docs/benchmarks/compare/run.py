"""원본 Style-Bert-VITS2 와 HayaKoe 의 속도·메모리를 같은 조건에서 비교한다.

원본은 PyPI 의 ``style-bert-vits2`` 를 별도 환경에 설치해 실행한다.
구현·디바이스 조합마다 별도 프로세스로 실행해야 메모리 피크가 섞이지 않는다.

    python run.py --impl hayakoe --device cpu
    python run.py --impl sbv2 --device cuda

결과는 JSON 한 줄로 출력한다.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import time

SPEAKER = "jvnv-F1-jp"
SBV2_SPEAKER_REPO = "litagin/style_bert_vits2_jvnv"
SBV2_SPEAKER_FILES = {
    "model": f"{SPEAKER}/{SPEAKER}_e160_s14000.safetensors",
    "config": f"{SPEAKER}/config.json",
    "style": f"{SPEAKER}/style_vectors.npy",
}
SBV2_BERT_REPO = "ku-nlp/deberta-v2-large-japanese-char-wwm"

TEXTS = {
    "short": "今日はいい天気ですね。",
    "medium": "旅の途中で不思議な街に辿り着きました。石畳の道を歩いていると、小さなカフェが見えてきました。",
    "long": (
        "旅の途中で不思議な街に辿り着きました。石畳の道を歩いていると、小さなカフェが見えてきました。"
        "店の中からは焼きたてのパンの香りが漂ってきて、思わず足を止めてしまいました。"
    ),
    "xlong": (
        "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
        "何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
        "吾輩はここで始めて人間というものを見た。しかもあとで聞くとそれは書生という人間中で一番獰悪な種族であったそうだ。"
        "この書生というのは時々我々を捕えて煮て食うという話である。"
        "しかしその当時は何という考もなかったから別段恐しいとも思わなかった。"
        "ただ彼の掌に載せられてスーと持ち上げられた時何だかフワフワした感じがあったばかりである。"
    ),
}
WARMUP_RUNS = 1
MEASURED_RUNS = 5


def load_sbv2(device: str):
    from huggingface_hub import hf_hub_download
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.nlp import bert_models
    from style_bert_vits2.tts_model import TTSModel

    bert_models.load_model(Languages.JP, SBV2_BERT_REPO)
    bert_models.load_tokenizer(Languages.JP, SBV2_BERT_REPO)
    paths = {
        key: hf_hub_download(SBV2_SPEAKER_REPO, filename)
        for key, filename in SBV2_SPEAKER_FILES.items()
    }
    model = TTSModel(paths["model"], paths["config"], paths["style"], device=device)

    def synthesize(text: str) -> float:
        sample_rate, audio = model.infer(text)
        return len(audio) / sample_rate

    return synthesize


def load_hayakoe(device: str):
    from hayakoe import TTS

    speaker = TTS(device=device).load(SPEAKER).prepare().speakers[SPEAKER]

    def synthesize(text: str) -> float:
        audio = speaker.generate(text)
        return len(audio.data) / audio.sr

    return synthesize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["sbv2", "hayakoe"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()

    synthesize = (load_sbv2 if args.impl == "sbv2" else load_hayakoe)(args.device)

    results = {}
    for name, text in TEXTS.items():
        for _ in range(WARMUP_RUNS):
            synthesize(text)
        elapsed, audio_seconds = [], 0.0
        for _ in range(MEASURED_RUNS):
            start = time.perf_counter()
            audio_seconds = synthesize(text)
            elapsed.append(time.perf_counter() - start)
        median = statistics.median(elapsed)
        results[name] = {
            "audio_s": round(audio_seconds, 2),
            "infer_s": round(median, 3),
            "speed_factor": round(audio_seconds / median, 2),
        }

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary = {
        "impl": args.impl,
        "device": args.device,
        "texts": results,
        "peak_rss_mb": round(peak_rss_mb),
    }
    if args.device == "cuda":
        import torch

        summary["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
