# FastAPI 集成

在 lifespan 中构建 `TTS` 单例,处理器通过 `speaker.agenerate()` 委托合成。两个文件即可启动服务器。

## 完整示例

**`app/tts.py`** — TTS 引擎构建 + 路由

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

**`app/main.py`** — lifespan 中加载单例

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

运行:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 关键要点

### 1. 在 lifespan 中创建单例

`build_tts_engine()` 是将说话人注册顺序集中在一处的工厂方法。在 lifespan 中调用后,跑完 `prepare(warmup=True, compile=True)` 并挂到 `app.state.tts`。

`compile=True` 会对共享 BERT 应用 `torch.compile`,使 steady-state 合成每句提速约 20%(约 80 秒预热 — 对长期运行的服务器来说很划算)。

`warmup=True` 在 CUDA 后端会预先执行虚拟推理,将 BERT 编译 · cuDNN 初始化成本提前到 prepare 阶段 — **第一个实际请求的延迟会显著降低**。

每个请求都新建 `TTS()` 会导致每次编译,实际服务不可行。请务必 **在应用生命周期内只维护一个**。

### 2. 异步处理器使用 `agenerate` / `astream`

在 FastAPI async 处理器中直接调用同步 `generate()` 会导致事件循环在合成期间停顿。HayaKoe 提供了 async 包装器。

| 同步 | 异步 |
|---|---|
| `speaker.generate(text)` | `await speaker.agenerate(text)` |
| `speaker.stream(text)` | `async for chunk in speaker.astream(text)` |

在异步处理器中请务必使用 async 包装器。

::: details 内部机制 — async 包装器做了什么
`agenerate` 通过 `asyncio.to_thread` 将同步 `generate` 卸载到工作线程。

`astream` 为每个流单独配备一个专用工作线程,按句子 yield。由于不使用共享的默认 executor,即使有很多流在等待,其他 `to_thread` 调用也不会被阻塞。
:::

### 3. 并发自动安全

`Speaker` 内部持有 `threading.Lock`,同一说话人的并发合成请求会自动串行化。

- **同一说话人** → 串行(共享同一 GPU/CPU 资源的必然结果)
- **不同说话人** → 并行(各说话人持有各自的锁)

想并行运行多个说话人的话,在 `build_tts_engine()` 中预先全部 `load` 即可。无需额外的池·队列实现。

流式传输(`astream` 等)仅在合成一个句子期间持有锁。因此同一说话人的多个流会按句子交替进行,慢速客户端不会阻塞其他请求。

::: tip 在 CPU 上同时服务多个说话人时请用 `cpu_threads`
ONNX 会话默认使用全部物理核心,因此多个说话人同时合成时,会话之间会争抢核心,反而变慢。

请像 `TTS(device="cpu", cpu_threads=4)` 这样,将会话线程数降到大约 `核心数 ÷ 预期并发请求数`。在 16 核上,4 个说话人并发请求的处理量提升了约 3.5 倍。
:::

## 流式响应

想按句子立即发送给客户端的话,组合使用 `astream_wav` 和 `StreamingResponse`。`astream_wav` 先输出一次流式 WAV 头,然后按句子 yield raw PCM,因此拼接后是一个有效的 WAV 流。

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

## 测试

```bash
# 一次性接收 WAV
curl "http://localhost:8000/api/tts?text=こんにちは&speaker_name=tsukuyomi" \
  --output hello.wav

# 流式接收
curl "http://localhost:8000/api/tts/stream?text=こんにちは、はじめまして。&speaker_name=tsukuyomi" \
  --output hello_stream.wav

# 健康检查
curl http://localhost:8000/health
```

## 常见问题

::: details 同时服务多个说话人内存开销大吗?
BERT 由所有说话人共享,每个说话人增加的仅是 synthesizer 部分。比想象的要轻量得多。

大致增长趋势(参考指标,因硬件·torch 版本而异):

- **CPU RAM** — 每说话人约 +330 MB
- **GPU VRAM** — 每说话人约 +280 MB

实测表和复现脚本在 [FAQ — 加载多个说话人时内存增加多少](/zh-CN/faq/#加载多个说话人时内存增加多少) 中整理。
:::

::: details `prepare()` 太慢了
原因分两路。

**1. 如果正在下载模型文件**

缓存中没有文件时 `prepare()` 会从 HF · S3 重新下载权重。仅 1 个说话人也在 1~2 GB 左右,因此在网络慢的环境中可能需要数分钟。

→ **解决方法**: 在 Docker 镜像构建时用 `pre_download()` 将权重烘焙到镜像中([Docker 镜像](/zh-CN/deploy/docker) 参考)。运行时的 `prepare()` 完全不走网络。

**2. 模型已有但 prepare 本身很慢**

CUDA 后端的 `compile=True` 只是用 `torch.compile` 包装 BERT,实际编译发生在首次推理时。首次编译耗时约 80 秒属于正常,此后请求使用编译好的图会很快。

有两个选择。

- **`prepare(warmup=True, compile=True)`** — 将 BERT 编译 + 虚拟推理也包含在 prepare 中。prepare 更久但 **第一个实际请求很快**。服务时推荐。
- **`prepare()`** (默认) — prepare 快速完成。开启 compile 的情况下 **第一个实际请求承担编译成本**。
:::

::: details 增加 worker 数能提升性能吗?
用 `uvicorn --workers N` 增加 worker 时,每个 worker 会 **单独加载模型**。内存变为 N 倍,如果只有 1 块 GPU 则 worker 之间会争抢 CUDA 上下文。

**CPU / GPU 都建议默认 `--workers 1`。**

- **GPU** — per-speaker lock 已经处理了并发,1 块 GPU 资源本来就是共享的,增加 worker 无益。
- **CPU** — ONNX Runtime 仅用 1 个请求就已通过 intra-op parallelism 利用全部核心。增加 worker 总处理量几乎不变,只增加内存。

没有特殊原因就用 1 个 worker。
:::

## 下一步

- 烘焙到镜像:[Docker 镜像](/zh-CN/deploy/docker)
- CPU / GPU 选哪个:[后端选择](/zh-CN/deploy/backend)
