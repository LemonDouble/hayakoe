# 문장 단위 스트리밍

HayaKoe는 긴 텍스트를 **한꺼번에 다 합성하지 않고, 문장이 나오는 대로 하나씩 흘려보내는** 스트리밍 모드를 지원합니다.

대화형 UI나 실시간 응답이 필요한 상황에서 첫 음성을 빠르게 내보낼 수 있습니다.

## 언제 쓰면 좋나요?

여러 문장짜리 텍스트를 합성한다고 생각해 보세요.

`generate()`는 모든 문장의 합성이 끝나야 wav를 돌려줍니다.

15 초짜리 오디오라면, 사용자는 합성이 모두 끝날 때까지 아무 소리도 듣지 못합니다.

반면 `stream()`은 첫 문장의 합성이 끝나는 즉시 그 chunk를 넘겨줍니다.

첫 문장을 재생하는 동안 다음 문장을 이어서 합성할 수 있으므로, 체감 지연이 크게 줄어듭니다.

## 기본 — 문장별로 chunk 받기

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
speaker = tts.speakers["jvnv-F1-jp"]

text = "こんにちは。私はイレイナ。旅の魔女です。"

for i, chunk in enumerate(speaker.stream(text)):
    chunk.save(f"chunk_{i:02d}.wav")
```

`speaker.stream()`은 각 문장을 `AudioResult` 하나로 yield하는 파이썬 제너레이터입니다.

`generate()`가 돌려주는 것과 같은 타입이므로 `.save()` · `.to_bytes()` · `.data`를 똑같이 쓸 수 있습니다.

예시 텍스트는 `。`에서 3 문장으로 나뉘므로, chunk 3 개가 순서대로 나옵니다.

## 파라미터는 `generate()`와 동일

`speed`, `pitch_scale`, `style`, `intonation_scale` 같은 [속도·운율 조절](./parameters) 파라미터를 그대로 사용할 수 있습니다.

```python
for chunk in speaker.stream(text, speed=0.95, style="Happy"):
    chunk.save(...)  # 또는 바로 오디오 디바이스에 write
```

## 문장 사이 무음은 자동으로 들어갑니다

두 번째 chunk부터는 맨 앞에 **앞 문장과의 사이를 채울 무음**이 자동으로 들어 있습니다.

덕분에 chunk를 순서대로 이어 붙이거나 재생하기만 해도 `generate()`로 한 번에 받은 결과와 같은 호흡이 나옵니다.

CPU (ONNX)와 GPU (PyTorch) 모두 Duration Predictor로 문장 경계의 pause를 미리 예측해 chunk 사이 간격에 반영합니다.

ONNX 백엔드는 화자를 ONNX로 export할 때 Synthesizer와 함께 내보낸 별도의 `duration_predictor.onnx` 모델을 CPU 세션으로 실행합니다.

두 경로 모두 문장 사이 무음을 최소 80 ms로 보장하므로, 예측값이 너무 짧게 나와도 문장이 부자연스럽게 붙지 않습니다.

::: info Duration Predictor가 뭐냐면
문장 사이를 얼마나 쉬는지에는 화자마다 고유한 습관이 있습니다.

HayaKoe는 이 pause 길이를 화자별로 학습된 작은 모델로 예측합니다.
:::

## 비동기 버전 — 웹 서버용

FastAPI 같은 async 런타임에서는 `astream_wav()`를 쓰세요.

`astream_wav()`는 스트리밍용 WAV 헤더를 먼저 한 번 내보낸 뒤 문장별 raw PCM을 yield하므로, 받은 bytes를 그대로 이어 붙이면 하나의 유효한 WAV 스트림이 됩니다.

```python
from fastapi.responses import StreamingResponse

@app.post("/tts")
async def tts(text: str):
    return StreamingResponse(speaker.astream_wav(text), media_type="audio/wav")
```

내부적으로는 별도 스레드에서 `stream()`의 각 chunk를 꺼내 yield하므로, 이벤트 루프를 블로킹하지 않습니다.

문장별 `AudioResult` 객체가 필요하면 `astream()`을 쓰면 됩니다.

::: danger chunk.to_bytes()를 이어붙이지 마세요
`to_bytes()`는 청크 하나만 담은 **완결 WAV 파일**을 반환합니다.

여러 청크의 `to_bytes()`를 이어 붙이면 헤더가 여러 개인 깨진 스트림이 되어, 플레이어가 첫 문장만 재생하거나 아예 재생하지 못합니다.

스트리밍 전송에는 `stream_wav()` / `astream_wav()`를 쓰세요.
:::

::: info 같은 화자의 다른 요청을 막지 않습니다
`stream()` / `astream()`은 문장 하나를 합성하는 동안만 화자별 락을 잡습니다.

그래서 같은 화자에 요청이 몰려도 문장 단위로 번갈아 진행되고, chunk를 느리게 소비하거나 제너레이터를 중간에 버려도 다른 요청을 막지 않습니다.
:::
