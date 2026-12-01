# ONNX 最佳化 / 量化

原版 Style-Bert-VITS2 基於 PyTorch,僅用 CPU 推論時速度慢且佔用大量記憶體。

HayaKoe 將 **BERT 匯出為 Q8 量化 ONNX,Synthesizer 匯出為 FP32 ONNX** 並在 ONNX Runtime 上執行,將 CPU 推論速度 **按文本長度提升了 1.3x ~ 3.2x**。

同時將 1 說話人推論時的 Peak RAM 從 **7,737 MB 降至 1,385 MB (-82%)**。

得益於同一路徑,**不僅 x86_64,aarch64 (Raspberry Pi 等) 也能用相同程式碼執行**。

## 不足之處

原版 SBV2 (CPU, PyTorch FP32) 有兩個不足。

- **速度** — 文本越長,推論時間比音訊時長增長得更陡。short (1.5 s 音訊) 倍速 1.54x,而 xlong (約 43 s 音訊) 推論 32.5 秒·倍速降至 1.34x。
- **記憶體** — 單說話人推論 Peak 記憶體約 7.7 GB,負擔較重。

## 分析

先看模型參數分布,全部參數中約 **84%** 集中在 BERT ([DeBERTa-v2-Large-Japanese](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm), 約 329 M),Synthesizer (VITS) 為 63 M 約 16%。

BERT 佔模型大部分,因此量化 BERT 預計可以大幅減少記憶體。在 PyTorch 中僅對 BERT 套用 Q8 Dynamic Quantization (`torch.quantization.quantize_dynamic`) 進行驗證。

| 設定 | 平均推論時間 | RAM |
|---|---|---|
| PyTorch BERT FP32 | 4.796 s | +1,698 MB |
| PyTorch BERT Q8 | 4.536 s | **+368 MB** (-78%) |

確認 BERT 量化雖不改善速度,但能大幅減少記憶體使用。

在此基礎上透過 **轉到 ONNX Runtime** 進一步確保速度改善。

ONNX Runtime 在載入模型時自動套用 [圖級最佳化](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)。

- **Kernel fusion** — 將連續多個運算合併為一個。例如將 Conv → BatchNorm → Activation 三步合為一步,消除中間結果的記憶體寫入和再讀取,減少記憶體存取從而加速。
- **Constant folding** — 將不論輸入如何始終產生相同值的運算在載入時預先計算好,推論時使用預計算值加速。
- **刪除不必要節點** — 找出未使用、重複或執行無意義運算的節點並刪除。

總之,重構為數學上等價但推論更最佳化的運算。

Synthesizer 參數量僅 63 M,量化的記憶體收益有限;在 FP16 下 SDP 內部的 flow 層(`rational_quadratic_spline`)數值不穩定;而 INT8 因以 Conv1d 為主的結構,dynamic quantization 幾乎無法套用,因此排除在量化對象之外。僅匯出為 ONNX 以獲取圖最佳化收益。

### BERT 最佳化

為確認量化是否影響音質,在同一文本·同一說話人下比較了 FP32 · Q8 · Q4 三種 BERT 設定的輸出(Synthesizer 均為 FP32 固定)。

> 旅の途中で不思議な街に辿り着きました。少し寄り道していきましょう。
>
> (旅途中來到了一個神奇的小鎮。稍微繞道走走吧。)

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="BERT dtype"
  :defaultIndex="0"
  :samples='[
    { value: "FP32", caption: "原版 baseline", src: "/hayakoe/deep-dive/quantization/fp32_med_ja.wav" },
    { value: "Q8",   caption: "INT8 dynamic quantization", src: "/hayakoe/deep-dive/quantization/q8_med_ja.wav" },
    { value: "Q4",   caption: "INT4 weight-only (MatMulNBits)", src: "/hayakoe/deep-dive/quantization/q4_med_ja.wav" }
  ]'
/>

FP32 和 Q8 在直接聽辨時難以一致地區分。

Q4 在大部分區間與 FP32 · Q8 相似,但在尾部可以聽到微小差異。

| 設定 | BERT 大小 | RAM (1 說話人) |
|---|---|---|
| FP32 | 1,157 MB | 1,599 MB |
| Q8 | 497 MB | 1,079 MB (-33%) |
| Q4 | 394 MB | 958 MB (-40%) |

判斷進一步 Q4 量化獲得的記憶體收益不足以彌補音質差異,決定 **預設使用 Q8**。

### Synthesizer 最佳化

BERT 佔參數的 84%,按理快速化 BERT 就能加速整體。

但實際分別測量 BERT 和 Synthesizer 的推論時間後發現,**CPU 時間的大部分消耗在 Synthesizer 側**。

PyTorch FP32 CPU 下的實測結果(5 次平均)。

| 文本 | BERT | Synthesizer | BERT 佔比 | Synth 佔比 |
|---|---|---|---|---|
| short (1.7 s) | 0.489 s | 0.885 s | 36% | **64%** |
| medium (5.3 s) | 0.602 s | 2.504 s | 19% | **81%** |
| long (7.8 s) | 0.690 s | 3.714 s | 16% | **84%** |
| xlong (30 s) | 1.074 s | 11.410 s | 9% | **91%** |

文本越長 Synthesizer 佔比越大,因為 BERT 對文本長度相對不敏感,而 Synthesizer 時間與要生成的音訊長度成正比增長。

實際僅量化 BERT Q8 時整體推論時間僅減少約 5%。

也就是說,**要提速必須最佳化 Synthesizer 部分**。

Synthesizer 採用 **僅 ONNX 轉換** 而非量化。

- FP16: SDP 內部的 flow 層(`rational_quadratic_spline`)因浮點誤差導致 assertion error。
- INT8: 以 Conv1d 為主的結構,dynamic quantization 幾乎無法套用(即使以 Q8 匯出,檔案大小也與 FP32 幾乎相同)。
- 參數量僅 63 M,量化的記憶體收益也有限。

由於轉換為 ONNX 並在 ONNX Runtime 上執行,前述圖級最佳化(kernel fusion · constant folding · 刪除不必要節點)同樣會套用到 Synthesizer。

### ONNX Runtime + `CPUExecutionProvider`

BERT 量化和 Synthesizer 圖最佳化都在 ONNX Runtime 上執行。

此外透過 [intra-op parallelism](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) 將單個運算分散到多個 CPU 核心,即使只有一個請求也能利用全部 CPU。

## 改善效果

### CPU 效能對比(倍速,同一硬體)

倍速 = 音訊時長 / 推論時間(值越大越快)。

| 設定 | short (1.5 s) | medium (8 s) | long (15 s) | xlong (43 s) |
|---|---|---|---|---|
| SBV2 PyTorch FP32 | 1.54x | 2.36x | 1.87x | 1.34x |
| **HayaKoe (Q8 BERT + FP32 ONNX)** | **2.26x** | **3.15x** | **3.99x** | **4.26x** |

相比 PyTorch FP32 的速度提升為 **按文本長度 1.3x ~ 3.2x**。

測量腳本為 [`docs/benchmarks/compare/run.py`](https://github.com/LemonDouble/hayakoe/blob/main/docs/benchmarks/compare/run.py),原版使用 PyPI 的 `style-bert-vits2` 2.5.0,以相同說話人(`jvnv-F1-jp`)·相同文本執行(Ryzen 9 3950X · RTX 3080,5 次中位數)。

### 記憶體(1 說話人推論 Peak)

| 設定 | RAM |
|---|---|
| SBV2 PyTorch FP32 | 7,737 MB |
| **HayaKoe (Q8 BERT + FP32 ONNX)** | **1,385 MB** (-82%) |
