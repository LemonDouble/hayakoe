**[한국어](https://github.com/LemonDouble/hayakoe/blob/main/README.md)** | **[日本語](https://github.com/LemonDouble/hayakoe/blob/main/README.ja.md)** | **[简体中文](https://github.com/LemonDouble/hayakoe/blob/main/README.zh-CN.md)** | **繁體中文** | **[English](https://github.com/LemonDouble/hayakoe/blob/main/README.en.md)**

# HayaKoe

基於 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) 的高速日語 TTS 函式庫。

**[文件網站](https://lemondouble.github.io/hayakoe/zh-TW/)** · **[試聽語音範例](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/#可以隨意製作這樣的語音)** · **[深入閱讀](https://lemondouble.github.io/hayakoe/zh-TW/deep-dive/)**

> 從安裝到參數調整、話者訓練、伺服器部署、架構詳解,所有內容都整理在 **[文件網站](https://lemondouble.github.io/hayakoe/zh-TW/)** 中。

> Based on [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02 (AGPL-3.0)

## 特色

- **ONNX 最佳化** — CPU 即時推論(相較於原版 Style-Bert-VITS2 快 1.3~3.2 倍,RAM 節省 82%)
- **無需 torch** — CPU 推論時無需 PyTorch 即可運行(輕量安裝)
- **簡潔 API** — 鏈式呼叫一行搞定 `TTS().load(...).prepare()`
- **資料來源可插拔** — HuggingFace / S3 / 本機路徑混合使用
- **Thread-safe** — 單例部署(FastAPI 等)支援同步/非同步兩種方式
- **JP-Extra 模型** — Style-Bert-VITS2 JP-Extra, DeBERTa JP
- **英語→片假名自動轉換** — 22 萬條外來語字典查詢(無額外相依)

## 安裝

### CPU(預設,無需 torch)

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

### GPU(需另行安裝 PyTorch CUDA)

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

預設模型會從 [HuggingFace](https://huggingface.co/lemondouble/hayakoe) 自動下載。

自行訓練的話者可以放在 private HF repo / S3 / 本機路徑的任意位置。

## 使用方式

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
tts.speakers["jvnv-F1-jp"].generate("こんにちは").save("output.wav")
```

若要在 GPU 上執行,只需將 `TTS()` 改為 `TTS(device="cuda")`。

### 官方話者

| 名稱 | 說明 | 風格 |
|------|------|------|
| `jvnv-F1-jp` | 女性話者 1 | Neutral, Happy, Sad, Angry, Fear, Surprise, Disgust |
| `jvnv-F2-jp` | 女性話者 2 | 〃 |
| `jvnv-M1-jp` | 男性話者 1 | 〃 |
| `jvnv-M2-jp` | 男性話者 2 | 〃 |
| `tsukuyomi_chan` | つくよみちゃん — 動漫風 | Neutral |
| `amitaro_normal` | あみたろ — 普通 | Neutral |
| `amitaro_runrun` | あみたろ — 興奮 | Neutral |
| `amitaro_yofukashi` | あみたろ — 沉穩 | Neutral |
| `amitaro_punsuka` | あみたろ — 生氣 | Neutral |
| `amitaro_sasayaki_a` | あみたろ — 耳語A | Neutral |
| `amitaro_sasayaki_b` | あみたろ — 耳語B | Neutral |

各話者的語音範例可以在 **[文件網站直接試聽](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/#可以隨意製作這樣的語音)**。

## 瞭解更多

- [第一個語音](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/first-voice) — 多句文本、以 bytes 接收、同時載入多個話者
- [速度・韻律調整](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/parameters) — 語速、音高、韻律起伏、風格、音素時間軸
- [自訂詞彙註冊](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/custom-words) — pyopenjtalk 不認識的專有名詞的讀音與重音
- [逐句串流產生](https://lemondouble.github.io/hayakoe/zh-TW/quickstart/streaming) — 從第一句開始立即播放
- [伺服器部署](https://lemondouble.github.io/hayakoe/zh-TW/deploy/) — FastAPI 單例部署、Docker 建置階段下載
- [FAQ](https://lemondouble.github.io/hayakoe/zh-TW/faq/) — 快取路徑、private HuggingFace · S3 資料來源、查看內部日誌
- [話者訓練](https://lemondouble.github.io/hayakoe/zh-TW/training/) — 從資料準備到訓練、品質報告、發布
- [深入瞭解](https://lemondouble.github.io/hayakoe/zh-TW/deep-dive/) — 架構與最佳化技術

## 授權

- 程式碼: AGPL-3.0(原版 Style-Bert-VITS2)
- 使用者字典模組 (`user_dict`): LGPL-3.0(源自 [VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine))
- JVNV 語音模型: CC BY-SA 4.0 ([JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus))
- 預訓練模型 (DeBERTa): CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm))
- 英語→片假名字典資料: GPL-3.0 ([loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo))

授權全文見 [LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LICENSE)、[LGPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LGPL_LICENSE) 與 [GPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/GPL_LICENSE) 檔案,發行套件(wheel)的 `hayakoe-*.dist-info/licenses/` 中也附帶全文。

## Credits

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) by litagin02
- [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2) by Fish Audio
- [JVNV Corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) — 日語情感語音語料庫
- [loanwords_gairaigo](https://github.com/jamesohortle/loanwords_gairaigo) by James O'Hortle — 英語→片假名字典資料
