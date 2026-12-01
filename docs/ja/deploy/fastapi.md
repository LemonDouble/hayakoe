# FastAPI 統合

lifespan で `TTS` シングルトンをビルドし、ハンドラーは `speaker.agenerate()` で合成を委譲する構造です。ファイル2つでサーバーが動きます。

## 完成例

**`app/tts.py`** — TTS エンジンビルド + ルーター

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

**`app/main.py`** — lifespan でシングルトンロード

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

実行：

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 重要ポイント

### 1. lifespan でシングルトンを作る

`build_tts_engine()` は話者登録順を一箇所にまとめたファクトリです。lifespan 内で呼び出した後 `prepare(warmup=True, compile=True)` まで実行して `app.state.tts` に付けます。

`compile=True` は共有 BERT に `torch.compile` を適用し、steady-state の合成を1文あたり約20%速くします（約80秒のウォームアップ — 長時間稼働するサーバーなら元が取れます）。

`warmup=True` は CUDA バックエンドでダミー推論を先行して、BERT コンパイル・cuDNN 初期化のコストを prepare 段階に前倒しします — **最初の実リクエストのレイテンシが目に見えて減ります**。

リクエストごとに `TTS()` を新規作成すると毎回モデルのロードとウォームアップが繰り返され、本番サービスが事実上不可能になります。必ず **アプリの存続期間中ひとつだけ** 維持してください。

### 2. 非同期ハンドラーは `agenerate` / `astream`

FastAPI async ハンドラーで同期の `generate()` をそのまま呼ぶとイベントループが合成時間中ずっと停止します。HayaKoe は async ラッパーを提供します。

| 同期 | 非同期 |
|---|---|
| `speaker.generate(text)` | `await speaker.agenerate(text)` |
| `speaker.stream(text)` | `async for chunk in speaker.astream(text)` |

非同期ハンドラーでは必ず async ラッパーを使ってください。

::: details 内部動作 — async ラッパーがやること
`agenerate` は `asyncio.to_thread` で同期 `generate` をワーカースレッドにオフロードします。

`astream` はストリームごとに専用のワーカースレッドをひとつ用意し、文単位で yield します。共有のデフォルト executor を使わないため、待機中のストリームが多くても他の `to_thread` 呼び出しがブロックされません。
:::

### 3. 並行性は自動的に安全

`Speaker` は内部に `threading.Lock` を持っており、同じ話者への同時合成リクエストを自動シリアライズします。

- **同じ話者** → シリアル（同じモデルインスタンスを共有するため）
- **異なる話者** → パラレル（各話者がそれぞれのロックを持つ）

複数話者を並列で動かしたければ `build_tts_engine()` で事前にすべて `load` しておけば良いです。追加のプール・キュー実装は不要です。

ストリーミング（`astream` など）は1文を合成している間だけロックを保持します。そのため同じ話者の複数ストリームは文単位で交互に進み、遅いクライアントが他のリクエストをブロックすることはありません。

::: tip CPU で複数話者を同時にサービングするなら `cpu_threads`
ONNX セッションはデフォルトで物理コアをすべて使うため、複数話者が同時に合成するとセッション同士がコアを奪い合い、かえって遅くなります。

`TTS(device="cpu", cpu_threads=4)` のようにセッションのスレッド数を `コア数 ÷ 想定同時リクエスト数` 程度まで下げてください。16 コアで 4 話者同時リクエストのスループットが約 3.5 倍に向上しました。
:::

## ストリーミングレスポンス

文単位ですぐにクライアントに送りたい場合は `astream_wav` と `StreamingResponse` を組み合わせます。`astream_wav` はストリーミング WAV ヘッダを1回出力した後、文単位の raw PCM を yield するため、つなげると1つの有効な WAV ストリームになります。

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

## テスト

```bash
# WAV を一度に受け取る
curl "http://localhost:8000/api/tts?text=こんにちは&speaker_name=tsukuyomi" \
  --output hello.wav

# ストリーミングで受け取る
curl "http://localhost:8000/api/tts/stream?text=こんにちは、はじめまして。&speaker_name=tsukuyomi" \
  --output hello_stream.wav

# ヘルスチェック
curl http://localhost:8000/health
```

## よくある質問

::: details 複数話者を同時にサービングするとメモリが多くかかりますか？
BERT はすべての話者が共有するため、話者あたり増えるのは synthesizer 分だけです。体感よりはるかに軽量です。

おおよその増加傾向（参考指標、ハードウェア・torch バージョンによって異なります）：

- **CPU RAM** — 話者あたり約 +330 MB
- **GPU VRAM** — 話者あたり約 +280 MB

実測表と再現スクリプトは [FAQ — 話者を複数ロードするとメモリはどれくらい増えますか](/ja/faq/#話者を複数ロードするとメモリはどれくらい増えますか) にまとめてあります。
:::

::: details `prepare()` が遅すぎます
原因は2つに分かれます。

**1. モデルファイルをその場でダウンロードしている場合**

キャッシュにファイルがなければ `prepare()` が HF・S3 から重みを新たにダウンロードします。話者1名分でも 1〜2 GB 前後あるため、ネットワークが遅い環境では数分かかる場合があります。

→ **解決策**：Docker イメージビルド時に `pre_download()` で重みをイメージ内に焼き込んでおいてください（[Docker イメージ](/ja/deploy/docker) 参照）。ランタイムの `prepare()` はネットワークをまったく経由しなくなります。

**2. モデルは既にあるのに prepare 自体が遅い場合**

CUDA バックエンドで `compile=True` は BERT を `torch.compile` でラップするだけで、実際のコンパイルは初回推論で行われます。初回コンパイルが約80秒かかるのは正常で、以降のリクエストからはコンパイル済みグラフで高速に動作します。

選択肢は2つです。

- **`prepare(warmup=True, compile=True)`** — BERT コンパイル + ダミー推論まで prepare に含む。prepare はより長くかかりますが **最初の実リクエストが速くなります**。サービング時に推奨。
- **`prepare()`**（デフォルト） — prepare を早く終わらせる。compile を有効にした場合 **最初の実リクエストがコンパイルコストを負担します**。
:::

::: details ワーカー数を増やすとパフォーマンスが上がりますか？
`uvicorn --workers N` でワーカーを増やすと各ワーカーが **モデルを別々にロード** します。メモリは N 倍に増え、GPU 1枚なら CUDA コンテキストの競合が発生します。

**CPU / GPU どちらでもデフォルトは `--workers 1` を推奨します。**

- **GPU** — per-speaker lock が既に並行性を処理し、1枚の GPU リソースはどのみち共有されるのでワーカー増設の利点がありません。
- **CPU** — ONNX Runtime がリクエスト1件でも intra-op parallelism ですべてのコアを活用します。ワーカーを増やしても総スループットはほぼ同じでメモリだけ増える可能性が高いです。

特別な理由がなければ1ワーカーにしてください。
:::

## 次のステップ

- イメージに焼き込み：[Docker イメージ](/ja/deploy/docker)
- CPU / GPU のどちら：[バックエンド選択](/ja/deploy/backend)
