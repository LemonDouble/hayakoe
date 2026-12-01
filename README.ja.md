**[한국어](https://github.com/LemonDouble/hayakoe/blob/main/README.md)** | **日本語** | **[简体中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-CN.md)** | **[繁體中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-TW.md)** | **[English](https://github.com/LemonDouble/hayakoe/blob/main/README.en.md)**

# HayaKoe

[Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)をベースにした高速日本語TTSライブラリ。

**[ドキュメントサイト](https://lemondouble.github.io/hayakoe/ja/)** · **[音声サンプルを聴く](https://lemondouble.github.io/hayakoe/ja/quickstart/#このような音声を自由に作れます)** · **[詳細解説](https://lemondouble.github.io/hayakoe/ja/deep-dive/)**

> インストールからパラメータ調整、話者学習、サーバーデプロイ、アーキテクチャ詳細まで、すべての内容を **[ドキュメントサイト](https://lemondouble.github.io/hayakoe/ja/)** にまとめています。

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

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

GPUで実行するには、`TTS()` を `TTS(device="cuda")` に変えるだけです。

### 公式話者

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

## もっと詳しく

- [初めての音声生成](https://lemondouble.github.io/hayakoe/ja/quickstart/first-voice) — 複数の文、bytesで受け取る、複数話者のロード
- [速度・韻律の調整](https://lemondouble.github.io/hayakoe/ja/quickstart/parameters) — 話速、ピッチ、抑揚、スタイル、phonemeタイミング
- [カスタム単語登録](https://lemondouble.github.io/hayakoe/ja/quickstart/custom-words) — pyopenjtalkが知らない固有名詞の読みとアクセント
- [文単位ストリーミング](https://lemondouble.github.io/hayakoe/ja/quickstart/streaming) — 最初の文からすぐに再生
- [サーバーデプロイ](https://lemondouble.github.io/hayakoe/ja/deploy/) — FastAPIシングルトンサービング、Dockerビルド時のダウンロード
- [FAQ](https://lemondouble.github.io/hayakoe/ja/faq/) — キャッシュパス、private HuggingFace・S3ソース、内部ログの確認
- [話者学習](https://lemondouble.github.io/hayakoe/ja/training/) — データ準備から学習、品質レポート、配布まで
- [詳細解説](https://lemondouble.github.io/hayakoe/ja/deep-dive/) — アーキテクチャと最適化手法

## ライセンス

- コード: AGPL-3.0（オリジナルのStyle-Bert-VITS2）
- ユーザー辞書モジュール (`user_dict`): LGPL-3.0（[VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine) 由来）
- JVNV音声モデル: CC BY-SA 4.0 ([JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus))
- 事前学習モデル (DeBERTa): CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm))
- 英語→カタカナ辞書データ: GPL-3.0 ([loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo))

ライセンス全文は [LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LICENSE)・[LGPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LGPL_LICENSE)・[GPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/GPL_LICENSE) にあり、配布パッケージ（wheel）の `hayakoe-*.dist-info/licenses/` にも同梱されます。

## Credits

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02
- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) by Fish Audio
- [JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) — 日本語感情音声コーパス
- [loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo) by James O'Hortle — 英語→カタカナ辞書データ
