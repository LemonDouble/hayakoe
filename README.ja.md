**[한국어](./README.md)** | **日本語** | **[简体中文](./README.zh-CN.md)** | **[繁體中文](./README.zh-TW.md)** | **[English](./README.en.md)**

# HayaKoe

[Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)をベースにした高速日本語TTSライブラリ。

**[ドキュメントサイト](https://lemondouble.github.io/hayakoe/ja/)** · **[音声サンプルを聴く](https://lemondouble.github.io/hayakoe/ja/quickstart/#このような音声を自由に作れます)** · **[ディープダイブ](https://lemondouble.github.io/hayakoe/ja/deep-dive/)**

> **📖 ドキュメントサイトをぜひご覧ください！** インストールからパラメータ調整、話者学習、サーバーデプロイ、アーキテクチャ詳細まですべてまとめています。
>
> [한국어](https://lemondouble.github.io/hayakoe/) · [日本語](https://lemondouble.github.io/hayakoe/ja/) · [简体中文](https://lemondouble.github.io/hayakoe/zh-CN/) · [繁體中文](https://lemondouble.github.io/hayakoe/zh-TW/) · [English](https://lemondouble.github.io/hayakoe/en/)

> Based on [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02 (AGPL-3.0)

## 特徴

- **ONNX最適化** — CPUリアルタイム推論（オリジナルのStyle-Bert-VITS2比1.3〜3.2倍高速、RAM 82%削減）
- **torch不要** — CPU推論時はPyTorchなしで動作（軽量インストール）
- **簡潔なAPI** — チェイニング1行 `TTS().load(...).prepare()`
- **ソースプラグ型** — HuggingFace / S3 / ローカルパスを混在利用可能
- **Thread-safe** — シングルトンサービング（FastAPIなど）で同期/非同期の両方に対応
- **JP-Extraモデル** — Style-Bert-VITS2 JP-Extra, DeBERTa JP
- **英語→カタカナ自動変換** — 22万エントリの外来語辞書ルックアップ（依存なし）

## インストール

### CPU（デフォルト、torch不要）

<details open>
<summary>pip</summary>

```bash
pip install hayakoe
```
</details>

<details>
<summary>uv</summary>

```bash
uv add hayakoe
```
</details>

<details>
<summary>Poetry</summary>

```bash
poetry add hayakoe
```
</details>

### GPU（PyTorch CUDAの別途インストールが必要）

<details open>
<summary>pip</summary>

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install hayakoe[gpu]
```
</details>

<details>
<summary>uv</summary>

```bash
uv add torch --index https://download.pytorch.org/whl/cu126
uv add hayakoe --extra gpu
```
</details>

<details>
<summary>Poetry</summary>

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
poetry add hayakoe -E gpu
```
</details>

デフォルトモデルは[HuggingFace](https://huggingface.co/lemondouble/hayakoe)から自動ダウンロードされます。
独自に学習した話者はprivate HF repo / S3 / ローカルパスのどこにでも配置できます。

## 使い方

### 基本

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

GPU推論（`prepare(compile=True)` でBERTに `torch.compile` を適用可能 — 約80秒のウォームアップと引き換えに文あたり約20%高速化。長時間稼働サーバーに推奨）：

```python
tts = TTS(device="cuda").load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

複数話者 + 独自ソース混在：

```python
tts = (
    TTS(device="cuda")
    .load("jvnv-F1-jp")                                 # 公式repo
    .load("my-voice", source="hf://me/private-voices")  # private HF
    .load("client-a", source="s3://tts-prod/voices")    # S3
    .load("dev-voice", source="file:///mnt/experiments") # ローカル
    .prepare()
)
```

パラメータ調整：

```python
speaker = tts.speakers["jvnv-F1-jp"]
audio = speaker.generate(
    "今日はどんな国に辿り着くのでしょうか。楽しみですね。",
    style="Happy",
    speed=0.9,
    sdp_ratio=0.2,
    noise=0.6,
    noise_w=0.8,
    pitch_scale=1.0,
    intonation_scale=1.0,
    style_weight=1.0,
)
```

### 利用可能な公式話者

| 名前 | 説明 | スタイル |
|------|------|----------|
| `jvnv-F1-jp` | 女性話者 1 | Neutral, Happy, Sad, Angry, Fear, Surprise, Disgust |
| `jvnv-F2-jp` | 女性話者 2 | 〃 |
| `jvnv-M1-jp` | 男性話者 1 | 〃 |
| `jvnv-M2-jp` | 男性話者 2 | 〃 |
| `tsukuyomi_chan` | つくよみちゃん — アニメ風 | Neutral |
| `amitaro_normal` | あみたろ — ノーマル | Neutral |
| `amitaro_runrun` | あみたろ — ワクワク | Neutral |
| `amitaro_yofukashi` | あみたろ — 落ち着き | Neutral |
| `amitaro_punsuka` | あみたろ — 怒り | Neutral |
| `amitaro_sasayaki_a` | あみたろ — ささやきA | Neutral |
| `amitaro_sasayaki_b` | あみたろ — ささやきB | Neutral |

各話者の音声サンプルは**[ドキュメントサイトで直接聴くことができます](https://lemondouble.github.io/hayakoe/ja/quickstart/#このような音声を自由に作れます)**。

### FastAPIシングルトンサービング

`Speaker` は内部の `threading.Lock` で同時呼び出しをシリアライズするため、1つの
`TTS` インスタンスを `app.state` に載せてすべてのリクエストで共有しても安全です。
同期ハンドラでは `generate()` / `stream()` を、asyncハンドラでは `agenerate()` /
`astream()` を呼び出してください（非同期バージョンは自動的に別スレッドにオフロード）。

```python
from contextlib import asynccontextmanager
from enum import Enum
from fastapi import Depends, FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from hayakoe import TTS, Speaker

SPEAKERS = ["jvnv-F1-jp", "jvnv-M1-jp"]

class SpeakerName(str, Enum):
    F1 = "jvnv-F1-jp"
    M1 = "jvnv-M1-jp"

@asynccontextmanager
async def lifespan(app: FastAPI):
    tts = TTS(device="cuda")
    for name in SPEAKERS:
        tts.load(name)
    tts.prepare(warmup=True, compile=True)  # 話者materialize + BERT compile + ウォームアップ
    app.state.tts = tts
    yield

app = FastAPI(lifespan=lifespan)

def get_speaker(name: SpeakerName, request: Request) -> Speaker:
    return request.app.state.tts.speakers[name.value]

@app.post("/tts/{name}")
async def tts_async(text: str, speaker: Speaker = Depends(get_speaker)):
    audio = await speaker.agenerate(text)
    return Response(audio.to_bytes(), media_type="audio/wav")

@app.post("/tts/{name}/stream")
async def tts_stream(text: str, speaker: Speaker = Depends(get_speaker)):
    return StreamingResponse(speaker.astream_wav(text), media_type="audio/wav")
```

### Docker / サーバー環境

ビルド時にはGPUなしでモデルをキャッシュにダウンロードするだけにし、ランタイムイメージで
同じ `cache_dir` から即座にロードします：

```dockerfile
# ビルド時 — イメージにモデルを含める（GPU不要）
RUN python -c "\
from hayakoe import TTS; \
TTS().load('jvnv-F1-jp').pre_download(device='cuda')"

# 実行時 — キャッシュから即座にロード
CMD ["python", "server.py"]
```

キャッシュルートはデフォルトで `$CWD/hayakoe_cache` であり、`HAYAKOE_CACHE` 環境変数または
`TTS(cache_dir=...)` で上書きできます。HuggingFace / S3 ソースはこのルート
配下にダウンロードされ、ローカルソースはコピーせず元のパスをそのまま読み込みます。

| メソッド | 役割 | GPU必要 | 用途 |
|----------|------|---------|------|
| `TTS(device=...).load(...)` | 話者スペック登録（ダウンロードなし） | X | 宣言 |
| `tts.pre_download(device=...)` | キャッシュにダウンロードのみ | X | Dockerビルド、CI |
| `tts.prepare()` | モデルロード（+ `compile=True` ならBERT compile） | 選択 | ランタイム初期化 |

### Private / 社内ソース

`hayakoe[s3]` extraをインストールすると `s3://` スキームが使用できます。
S3互換エンドポイント（MinIO、R2など）は `AWS_ENDPOINT_URL_S3` 環境変数で指定します。

```bash
pip install hayakoe[s3]
```

```python
tts = (
    TTS(
        device="cuda",
        bert_source="s3://models/bert",          # BERTも社内ミラーから
        hf_token="hf_...",                        # private HF用
        cache_dir="/var/cache/hayakoe",
    )
    .load("my-voice", source="s3://models/voices")
    .prepare()
)
```

## ユーザー辞書

pyopenjtalkが認識しない固有名詞の発音を登録できます。

```python
tts = TTS().load("jvnv-F1-jp").prepare()

# 読みのみ登録（アクセントは平板）
tts.add_word(surface="担々麺", reading="タンタンメン")

# アクセント位置も指定（3番目のモーラの後でピッチ下降）
tts.add_word(surface="担々麺", reading="タンタンメン", accent=3)
```

## ロギング

HayaKoe は loguru のライブラリ慣例に従い、デフォルトでは内部ログを出力せず、ホストアプリのロギング設定にも一切触れません。

```python
from loguru import logger

logger.enable("hayakoe")  # 内部ログを有効化（モデルロードの進行状況など）
```

## アーキテクチャ

```
TTS (エンジン)
├── BERT DeBERTa Q8 (ONNX)  ← 自動ダウンロード
│
├── speakers["jvnv-F1-jp"]  → Synthesizer ONNX + style vectors
├── speakers["jvnv-F2-jp"]  → ...
└── ...
```

- **CPU**: ONNX Runtime (BERT Q8 + Synthesizer FP32)
- **GPU**: PyTorch FP32 — `prepare(compile=True)` でBERTに `torch.compile` を選択適用

## 開発ツール (Dev Tools)

モデル学習からデプロイ準備までをサポートするインタラクティブCLIです。

```bash
uv run poe cli
```

| ステップ | 機能 | 説明 |
|----------|------|------|
| ① 学習 | データ前処理 + モデル学習 | 音声データでTTSモデルを学習します |
| ② 品質レポート | チェックポイントごとの音声比較 | 学習したチェックポイントの音声を比較試聴します（HTML） |
| ③ ONNXエクスポート | CPU推論用モデル変換 | GPUのない環境で推論するには必要です。GPUのみで推論するならスキップ可 |
| ④ ベンチマーク | CPU/GPU推論速度測定 | リアルタイム比の倍速を測定します（HTMLレポート） |
| ⑤ デプロイ (Publish) | HF / S3 / ローカルへモデルアップロード | 学習した話者をprivate repoやバケットにアップロードし、`TTS(...).load(source=...)` で取得できるようにします |

## ライセンス

- コード: AGPL-3.0（オリジナルのStyle-Bert-VITS2）
- ユーザー辞書モジュール (`user_dict`): LGPL-3.0（[VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine) 由来）
- JVNV音声モデル: CC BY-SA 4.0 ([JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus))
- 事前学習モデル (DeBERTa): CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm))
- 英語→カタカナ辞書データ: GPL-3.0 ([loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo))

ライセンス全文は [LICENSE](./LICENSE)・[LGPL_LICENSE](./LGPL_LICENSE)・[GPL_LICENSE](./GPL_LICENSE) にあり、配布パッケージ（wheel）の `hayakoe-*.dist-info/licenses/` にも同梱されます。

## Credits

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02
- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) by Fish Audio
- [JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) — 日本語感情音声コーパス
- [loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo) by James O'Hortle — 英語→カタカナ辞書データ
