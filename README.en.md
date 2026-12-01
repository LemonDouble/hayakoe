**[한국어](https://github.com/LemonDouble/hayakoe/blob/main/README.md)** | **[日本語](https://github.com/LemonDouble/hayakoe/blob/main/README.ja.md)** | **[简体中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-CN.md)** | **[繁體中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-TW.md)** | **English**

# HayaKoe

A high-speed Japanese TTS library based on [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2).

**[Documentation](https://lemondouble.github.io/hayakoe/en/)** · **[Listen to Voice Samples](https://lemondouble.github.io/hayakoe/en/quickstart/#voices-you-can-create)** · **[Deep Dive](https://lemondouble.github.io/hayakoe/en/deep-dive/)**

> Everything from installation and parameter tuning to speaker training, server deployment, and architecture details is covered on the **[documentation site](https://lemondouble.github.io/hayakoe/en/)**.

> Based on [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02 (AGPL-3.0)

## Features

- **ONNX Optimized** — Real-time CPU inference (1.3–3.2x faster than original Style-Bert-VITS2, 82% RAM savings)
- **No torch required** — Runs without PyTorch for CPU inference (lightweight installation)
- **Simple API** — One-line chaining `TTS().load(...).prepare()`
- **Pluggable Sources** — Mix and match HuggingFace / S3 / local paths
- **Thread-safe** — Supports both sync and async in singleton serving (FastAPI, etc.)
- **JP-Extra Model** — Style-Bert-VITS2 JP-Extra, DeBERTa JP
- **Auto English-to-Katakana Conversion** — 220K-entry loanword dictionary lookup (no dependencies)

## Installation

### CPU (default, no torch required)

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

### GPU (requires separate PyTorch CUDA installation)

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

The default model is automatically downloaded from [HuggingFace](https://huggingface.co/lemondouble/hayakoe).

Custom-trained speakers can be stored anywhere — private HF repo / S3 / local path.

## Usage

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

To run on GPU, just replace `TTS()` with `TTS(device="cuda")`.

### Official Speakers

| Name | Description | Styles |
|------|-------------|--------|
| `jvnv-F1-jp` | Female Speaker 1 | Neutral, Happy, Sad, Angry, Fear, Surprise, Disgust |
| `jvnv-F2-jp` | Female Speaker 2 | 〃 |
| `jvnv-M1-jp` | Male Speaker 1 | 〃 |
| `jvnv-M2-jp` | Male Speaker 2 | 〃 |
| `tsukuyomi_chan` | Tsukuyomi-chan — Anime-style | Neutral |
| `amitaro_normal` | Amitaro — Normal | Neutral |
| `amitaro_runrun` | Amitaro — Excited | Neutral |
| `amitaro_yofukashi` | Amitaro — Calm | Neutral |
| `amitaro_punsuka` | Amitaro — Angry | Neutral |
| `amitaro_sasayaki_a` | Amitaro — Whisper A | Neutral |
| `amitaro_sasayaki_b` | Amitaro — Whisper B | Neutral |

You can **[listen to voice samples for each speaker on the documentation site](https://lemondouble.github.io/hayakoe/en/quickstart/#voices-you-can-create)**.

## Learn More

- [First Voice](https://lemondouble.github.io/hayakoe/en/quickstart/first-voice) — multiple sentences, getting bytes, loading multiple speakers
- [Speed & Prosody](https://lemondouble.github.io/hayakoe/en/quickstart/parameters) — speech speed, pitch, intonation, style, phoneme timing
- [Custom Words](https://lemondouble.github.io/hayakoe/en/quickstart/custom-words) — readings and accents for proper nouns pyopenjtalk doesn't know
- [Sentence Streaming](https://lemondouble.github.io/hayakoe/en/quickstart/streaming) — start playback from the first sentence
- [Deploy](https://lemondouble.github.io/hayakoe/en/deploy/) — FastAPI singleton serving, downloading models at Docker build time
- [FAQ](https://lemondouble.github.io/hayakoe/en/faq/) — cache paths, private HuggingFace · S3 sources, viewing internal logs
- [Speaker Training](https://lemondouble.github.io/hayakoe/en/training/) — from data preparation to training, quality reports, and publishing
- [Deep Dive](https://lemondouble.github.io/hayakoe/en/deep-dive/) — architecture and optimization techniques

## License

- Code: AGPL-3.0 (original Style-Bert-VITS2)
- User dictionary module (`user_dict`): LGPL-3.0 (derived from [VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine))
- JVNV Voice Models: CC BY-SA 4.0 ([JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus))
- Pretrained Model (DeBERTa): CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm))
- English-to-Katakana Dictionary Data: GPL-3.0 ([loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo))

Full license texts are available in [LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LICENSE) · [LGPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LGPL_LICENSE) · [GPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/GPL_LICENSE), and are also bundled with the distributed package (wheel) under `hayakoe-*.dist-info/licenses/`.

## Credits

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02
- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) by Fish Audio
- [JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) — Japanese emotional speech corpus
- [loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo) by James O'Hortle — English-to-Katakana dictionary data
