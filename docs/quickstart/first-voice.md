# 첫 음성 만들기

설치가 끝났다면, 이제 실제로 wav 파일을 하나 만들어 볼 차례입니다.

이 페이지는 가장 기본이 되는 "텍스트 한 줄 → wav 한 개" 흐름과, 거기서 자연스럽게 이어지는 몇 가지 변형을 다룹니다.

## 기본 — 한 문장을 wav로 저장하기

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()

speaker = tts.speakers["jvnv-F1-jp"]
speaker.generate("こんにちは、はじめまして。").save("hello.wav")
```

`TTS()`와 `load()`는 엔진과 화자의 설정만 등록합니다.

모델을 디스크에 내려받고 메모리에 올리는 작업은 `prepare()`를 호출할 때 일어납니다.

`speakers`는 준비된 화자를 이름으로 꺼내 쓸 수 있는 dict입니다.

::: tip GPU로 돌리고 싶다면
먼저 GPU extras가 설치되어 있어야 합니다 ([설치 — GPU 설치 (CUDA)](./install#gpu-설치-cuda)).

그다음에는 `TTS()`를 `TTS(device="cuda")`로 바꾸기만 하면 됩니다.

나머지 코드는 같습니다.

다만 첫 호출은 CUDA 초기화 때문에 조금 느릴 수 있습니다.
:::

## 여러 문장은 그대로 넣으면 됩니다

텍스트는 문장 경계(`。`, `！`, `？`, `!`, `?`, 개행)에서 자동으로 나뉘고, 문장 사이에는 자연스러운 길이의 무음이 들어갑니다.

```python
text = """
こんにちは。今日はいい天気ですね。
散歩でもしましょうか？
"""

speaker.generate(text).save("long.wav")
```

문장 사이 무음(pause)의 길이는 Duration Predictor가 예측합니다.

이 예측기는 **화자마다 따로** 학습되어 있어서, 문장 사이를 얼마나 쉬는지에 화자 고유의 호흡이 그대로 반영됩니다.

## wav 파일 말고 bytes로 받기

합성 결과를 FastAPI 같은 웹 서버에서 바로 응답으로 돌려주려면 `to_bytes()`를 씁니다.

반환값은 WAV 파일 전체를 담은 bytes입니다.

```python
audio = speaker.generate("テストです。")
payload: bytes = audio.to_bytes()
```

## 여러 화자를 한 번에 올리기

`load()`는 체이닝을 지원하므로 여러 화자를 이어서 등록할 수 있습니다.

```python
tts = (
    TTS()
    .load("jvnv-F1-jp")
    .load("jvnv-F2-jp")
    .load("jvnv-M1-jp")
    .load("jvnv-M2-jp")
    .prepare()
)

for name, speaker in tts.speakers.items():
    speaker.generate("おはようございます。").save(f"{name}.wav")
```

BERT는 모든 화자가 공유하므로, 화자를 하나 추가할 때 늘어나는 메모리는 BERT보다 훨씬 작은 Synthesizer 분량뿐입니다.

그래서 화자 4 명을 올려도 RAM이 4 배가 되지는 않습니다.

실제 측정치와 재현 방법은 [FAQ — 화자를 여러 명 올리면 메모리가 얼마나 더 드나요?](/faq/#화자를-여러-명-올리면-메모리가-얼마나-더-드나요)에 따로 정리해 두었습니다.

## 속도나 피치만 살짝 바꾸고 싶을 때

`generate()`는 말속도·피치·억양을 직접 조절할 수 있는 파라미터를 받습니다.

```python
speaker.generate(
    "今日はどんな国に辿り着くのでしょうか。",
    speed=0.95,        # 살짝 느리게
    pitch_scale=1.05,  # 살짝 높게
).save("tuned.wav")
```

사용 가능한 파라미터와 권장 범위는 [속도·운율 조절](./parameters)에 정리해 두었습니다.
