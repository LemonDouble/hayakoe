**[한국어](https://github.com/LemonDouble/hayakoe/blob/main/README.md)** | **[日本語](https://github.com/LemonDouble/hayakoe/blob/main/README.ja.md)** | **简体中文** | **[繁體中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-TW.md)** | **[English](https://github.com/LemonDouble/hayakoe/blob/main/README.en.md)**

# HayaKoe

基于 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) 的高速日语 TTS 库。

**[文档站点](https://lemondouble.github.io/hayakoe/zh-CN/)** · **[试听语音样本](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/#可以随意制作这样的语音)** · **[深入阅读](https://lemondouble.github.io/hayakoe/zh-CN/deep-dive/)**

> 从安装到参数调节、话者训练、服务器部署、架构详解，所有内容都已整理在 **[文档站点](https://lemondouble.github.io/hayakoe/zh-CN/)** 中。

> Based on [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02 (AGPL-3.0)

## 特点

- **ONNX 优化** — CPU 实时推理（相比原版 Style-Bert-VITS2 快 1.3~3.2 倍，RAM 节省 82%）
- **无需 torch** — CPU 推理时无需 PyTorch 即可运行（轻量安装）
- **简洁 API** — 链式调用一行搞定 `TTS().load(...).prepare()`
- **数据源可插拔** — HuggingFace / S3 / 本地路径混合使用
- **Thread-safe** — 单例部署（FastAPI 等）支持同步/异步两种方式
- **JP-Extra 模型** — Style-Bert-VITS2 JP-Extra, DeBERTa JP
- **英语→片假名自动转换** — 22 万条外来语词典查找（无额外依赖）

## 安装

### CPU（默认，无需 torch）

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

### GPU（需另行安装 PyTorch CUDA）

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

默认模型会从 [HuggingFace](https://huggingface.co/lemondouble/hayakoe) 自动下载。

自行训练的话者可以放在 private HF repo / S3 / 本地路径的任意位置。

## 使用方法

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

要在 GPU 上运行，只需将 `TTS()` 改为 `TTS(device="cuda")`。

### 官方话者

| 名称 | 说明 | 风格 |
|------|------|------|
| `jvnv-F1-jp` | 女性话者 1 | Neutral, Happy, Sad, Angry, Fear, Surprise, Disgust |
| `jvnv-F2-jp` | 女性话者 2 | 〃 |
| `jvnv-M1-jp` | 男性话者 1 | 〃 |
| `jvnv-M2-jp` | 男性话者 2 | 〃 |
| `tsukuyomi_chan` | つくよみちゃん — 动漫风 | Neutral |
| `amitaro_normal` | あみたろ — 普通 | Neutral |
| `amitaro_runrun` | あみたろ — 兴奋 | Neutral |
| `amitaro_yofukashi` | あみたろ — 沉稳 | Neutral |
| `amitaro_punsuka` | あみたろ — 生气 | Neutral |
| `amitaro_sasayaki_a` | あみたろ — 耳语A | Neutral |
| `amitaro_sasayaki_b` | あみたろ — 耳语B | Neutral |

各话者的语音样本可以在 **[文档站点直接试听](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/#可以随意制作这样的语音)**。

## 了解更多

- [第一个语音](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/first-voice) — 多句文本、以 bytes 接收、加载多个话者
- [速度·韵律调节](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/parameters) — 语速、音高、语调、风格、phoneme 时间信息
- [自定义词汇注册](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/custom-words) — pyopenjtalk 不认识的专有名词的读音与重音
- [逐句流式生成](https://lemondouble.github.io/hayakoe/zh-CN/quickstart/streaming) — 从第一句开始立即播放
- [服务器部署](https://lemondouble.github.io/hayakoe/zh-CN/deploy/) — FastAPI 单例部署、Docker 构建阶段下载
- [FAQ](https://lemondouble.github.io/hayakoe/zh-CN/faq/) — 缓存路径、private HuggingFace · S3 数据源、查看内部日志
- [话者训练](https://lemondouble.github.io/hayakoe/zh-CN/training/) — 从数据准备到训练、质量报告、发布
- [深入了解](https://lemondouble.github.io/hayakoe/zh-CN/deep-dive/) — 架构与优化技术

## 许可证

- 代码: AGPL-3.0（原版 Style-Bert-VITS2）
- 用户词典模块 (`user_dict`): LGPL-3.0（源自 [VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine)）
- JVNV 语音模型: CC BY-SA 4.0 ([JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus))
- 预训练模型 (DeBERTa): CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm))
- 英语→片假名词典数据: GPL-3.0 ([loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo))

许可证全文见 [LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LICENSE)、[LGPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LGPL_LICENSE) 和 [GPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/GPL_LICENSE) 文件，发行包（wheel）的 `hayakoe-*.dist-info/licenses/` 中也附带全文。

## Credits

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02
- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) by Fish Audio
- [JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) — 日语情感语音语料库
- [loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo) by James O'Hortle — 英语→片假名词典数据
