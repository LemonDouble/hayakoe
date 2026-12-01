# FastAPI 통합

이 예제는 lifespan에서 `TTS` 싱글톤을 만들고, 핸들러가 `speaker.agenerate()`에 합성을 맡기는 구조입니다.

서버는 파일 두 개만으로 동작합니다.

## 완성된 예제

**`app/tts.py`**: TTS 엔진 빌드 + 라우터

```python
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from hayakoe import TTS

HAYAKOE_VOICES_SOURCE = "hf://me/my-voices"
SPEAKERS = ("tsukuyomi",)

router = APIRouter(prefix="/api/tts")


def build_tts_engine() -> TTS:
    tts = TTS(device="cuda")
    for name in SPEAKERS:
        tts.load(name, source=HAYAKOE_VOICES_SOURCE)
    return tts


@router.get("")
async def synthesize(
    request: Request,
    text: str,
    speaker_name: str = "tsukuyomi",
    speed: float = 1.0,
):
    tts: TTS = request.app.state.tts
    if speaker_name not in tts.speakers:
        raise HTTPException(status_code=404, detail=f"Unknown speaker: {speaker_name}")
    audio = await tts.speakers[speaker_name].agenerate(text, speed=speed)
    return Response(audio.to_bytes(), media_type="audio/wav")
```

**`app/main.py`**: lifespan에서 싱글톤 로드

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.tts import build_tts_engine, router as tts_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    tts = build_tts_engine()
    tts.prepare(warmup=True, compile=True)
    app.state.tts = tts
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(tts_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
```

실행:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 핵심 포인트

### 1. lifespan에서 싱글톤 만들기

`build_tts_engine()`은 화자 등록을 한곳에 모아 둔 팩토리입니다.

lifespan 안에서 이 함수를 호출하고 `prepare(warmup=True, compile=True)`까지 실행한 뒤, 결과를 `app.state.tts`에 저장합니다.

`compile=True`는 공용 BERT에 `torch.compile`을 적용해 steady-state 합성을 문장당 약 20% 빠르게 합니다 (워밍업에 약 80 초가 걸리지만, 오래 실행되는 서버에서는 그만한 가치가 있습니다).

`warmup=True`는 CUDA 백엔드에서 더미 추론을 미리 실행해 BERT 컴파일과 cuDNN 초기화 비용을 prepare 단계로 앞당깁니다.

그래서 **첫 실제 요청의 지연이 눈에 띄게 줄어듭니다**.

요청마다 `TTS()`를 새로 만들면 매번 모델 로드와 워밍업이 반복되어 실서비스가 사실상 불가능합니다.

반드시 **앱 수명 동안 하나만** 유지하세요.

### 2. 비동기 핸들러는 `agenerate` / `astream`

FastAPI async 핸들러에서 동기 `generate()`를 그대로 부르면 합성이 끝날 때까지 이벤트 루프가 멈춥니다.

그래서 HayaKoe는 async 래퍼를 제공합니다.

| 동기 | 비동기 |
|---|---|
| `speaker.generate(text)` | `await speaker.agenerate(text)` |
| `speaker.stream(text)` | `async for chunk in speaker.astream(text)` |

비동기 핸들러에서는 반드시 async 래퍼를 쓰세요.

::: details 내부 동작 — async 래퍼가 하는 일
`agenerate`는 `asyncio.to_thread`로 동기 `generate`를 워커 스레드에 오프로드합니다.

`astream`은 스트림마다 전용 워커 스레드를 하나씩 두고 문장 단위로 yield합니다.

공유 기본 executor를 쓰지 않으므로, 대기 중인 스트림이 많아도 다른 `to_thread` 호출이 막히지 않습니다.
:::

### 3. 동시성은 자동으로 안전

`Speaker`는 내부에 `threading.Lock`을 가지고 있어서, 같은 화자에 대한 동시 합성 요청을 자동으로 직렬화합니다.

- **같은 화자** → 직렬 (같은 모델 인스턴스를 공유하므로)
- **다른 화자** → 병렬 (각 화자가 각자의 락을 가짐)

여러 화자를 병렬로 합성하고 싶다면 `build_tts_engine()`에서 미리 전부 `load`해 두면 됩니다.

풀이나 큐를 따로 구현할 필요는 없습니다.

스트리밍(`astream` 등)은 문장 하나를 합성하는 동안만 락을 잡습니다.

그래서 같은 화자의 스트림 여러 개가 문장 단위로 번갈아 진행되고, 느린 클라이언트가 다른 요청을 막지 않습니다.

::: tip CPU에서 여러 화자를 동시에 서빙한다면 `cpu_threads`
ONNX 세션은 기본적으로 물리 코어를 전부 쓰기 때문에, 여러 화자가 동시에 합성하면 세션끼리 코어를 두고 경쟁해 오히려 느려집니다.

`TTS(device="cpu", cpu_threads=4)`처럼 세션 스레드 수를 `코어 수 ÷ 예상 동시 요청 수` 정도로 낮추세요.

16 코어 환경에서 4 화자 동시 요청의 처리량이 약 3.5 배 올랐습니다.
:::

## 스트리밍 응답

합성 결과를 문장 단위로 바로 클라이언트에 보내려면 `astream_wav`와 `StreamingResponse`를 조합합니다.

`astream_wav`는 스트리밍 WAV 헤더를 한 번 내보낸 뒤 문장별 raw PCM을 yield하므로, 이를 이어 붙이면 하나의 유효한 WAV 스트림이 됩니다.

```python
from fastapi.responses import StreamingResponse


@router.get("/stream")
async def synthesize_stream(
    request: Request,
    text: str,
    speaker_name: str = "tsukuyomi",
):
    tts: TTS = request.app.state.tts
    speaker = tts.speakers[speaker_name]

    return StreamingResponse(speaker.astream_wav(text), media_type="audio/wav")
```

## 테스트

```bash
# WAV 한 번에 받기
curl "http://localhost:8000/api/tts?text=こんにちは&speaker_name=tsukuyomi" \
  --output hello.wav

# 스트리밍 받기
curl "http://localhost:8000/api/tts/stream?text=こんにちは、はじめまして。&speaker_name=tsukuyomi" \
  --output hello_stream.wav

# 헬스체크
curl http://localhost:8000/health
```

## 자주 묻는 질문

::: details 여러 화자를 동시에 서빙하면 메모리가 많이 드나요?
BERT는 모든 화자가 공유하므로, 화자를 추가할 때 늘어나는 메모리는 Synthesizer 분량뿐입니다.

생각보다 훨씬 가볍습니다.

대략적인 증가 경향은 다음과 같습니다 (참고용 수치이며, 하드웨어·torch 버전에 따라 달라집니다).

- **CPU RAM**: 화자당 약 +330 MB
- **GPU VRAM**: 화자당 약 +280 MB

실측 표와 재현 스크립트는 [FAQ — 화자를 여러 명 올리면 메모리가 얼마나 더 드나요](/faq/#화자를-여러-명-올리면-메모리가-얼마나-더-드나요)에 정리해 두었습니다.
:::

::: details `prepare()`가 너무 느립니다
원인은 두 가지입니다.

**1. 모델 파일을 그때 내려받고 있다면**

캐시에 파일이 없으면 `prepare()`가 HF · S3에서 가중치를 새로 내려받습니다.

화자 1 명만 해도 1~2 GB 안팎이므로, 네트워크가 느린 환경에서는 몇 분이 걸릴 수도 있습니다.

→ **해결**: Docker 이미지 빌드 시점에 `pre_download()`로 가중치를 이미지 안에 포함해 두세요 ([Docker 이미지](/deploy/docker) 참고).

그러면 런타임의 `prepare()`는 네트워크에 전혀 접속하지 않습니다.

**2. 모델은 이미 있는데 prepare 자체가 느리다면**

CUDA 백엔드에서 `compile=True`는 BERT를 `torch.compile`로 감싸기만 하고, 실제 컴파일은 첫 추론에서 일어납니다.

첫 컴파일에 약 80 초가 걸리는 것은 정상이며, 이후 요청부터는 컴파일된 그래프로 빠르게 실행됩니다.

선택지는 두 가지입니다.

- **`prepare(warmup=True, compile=True)`**: BERT 컴파일과 더미 추론까지 prepare에서 처리합니다. prepare는 더 오래 걸리지만 **첫 실제 요청이 빠릅니다**. 서빙에는 이 방식을 권장합니다.
- **`prepare()`** (기본값): prepare가 빨리 끝납니다. 대신 compile을 켰다면 **첫 실제 요청이 컴파일 비용을 떠안습니다**.
:::

::: details 워커 수를 늘리면 성능이 올라가나요?
`uvicorn --workers N`으로 워커를 늘리면 각 워커가 **모델을 따로 로드**합니다.

그래서 메모리는 N 배로 늘고, GPU가 1 장이면 워커끼리 CUDA 컨텍스트를 두고 경쟁하게 됩니다.

**CPU / GPU 어느 쪽이든 기본은 `--workers 1`을 권장합니다.**

- **GPU**: 화자별 락이 이미 동시성을 처리하고, GPU 1 장의 자원은 어차피 공유되므로 워커를 늘려도 이득이 없습니다.
- **CPU**: ONNX Runtime은 요청 1 건만으로도 intra-op parallelism으로 코어 전체를 활용합니다. 워커를 늘려도 총 처리량은 거의 그대로이고 메모리만 늘어날 가능성이 높습니다.

특별한 이유가 없으면 워커를 1 개로 두세요.
:::

## 다음 단계

- 이미지로 굽기: [Docker 이미지](/deploy/docker)
- CPU / GPU 중 어느 쪽을 쓸지: [백엔드 선택](/deploy/backend)
