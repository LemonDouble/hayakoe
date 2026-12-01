# ONNX 최적화 / 양자화

원본 Style-Bert-VITS2는 PyTorch 기반이라 CPU 단독으로 추론하면 느리고 메모리를 많이 썼습니다.

HayaKoe는 **BERT를 Q8 양자화된 ONNX로, Synthesizer를 FP32 ONNX로** 내보내고 ONNX Runtime 위에서 실행하여, CPU 추론 속도를 **텍스트 길이에 따라 1.3× ~ 3.2× 향상**시켰습니다.

동시에 화자 1 명을 추론할 때의 Peak RAM도 **7,737 MB → 1,385 MB (−82%)** 로 줄였습니다.

또 ONNX Runtime 기반인 덕분에 **x86_64뿐 아니라 aarch64 (Raspberry Pi 등)에서도 같은 코드로 동작**합니다.

## 아쉬운 점

원본 SBV2 (CPU, PyTorch FP32)에는 두 가지 아쉬운 점이 있었습니다.

- **속도**: 텍스트가 길어질수록 추론 시간이 오디오 길이보다 가파르게 늘어납니다. short (1.5 s 분량)에서는 배속이 1.54× 수준이지만, xlong (약 43 s 분량)에서는 추론에 32.5 초가 걸려 배속이 1.34×로 떨어집니다.
- **메모리**: 화자 1 명을 추론할 때 Peak 메모리가 약 7.7 GB로, 부담스러운 규모입니다.

## 분석

먼저 모델 파라미터 분포를 보면, 전체의 약 **84%** 가 BERT ([DeBERTa-v2-Large-Japanese](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm), 약 329 M)에 집중되어 있고, Synthesizer (VITS)는 63 M으로 약 16%입니다.

BERT가 모델의 대부분을 차지하므로, BERT를 양자화하면 메모리를 크게 줄일 수 있을 것으로 예상했습니다.

이를 검증하기 위해 PyTorch에서 BERT에만 Q8 Dynamic Quantization (`torch.quantization.quantize_dynamic`)을 적용해 봤습니다.

| 구성 | 평균 추론 시간 | RAM |
|---|---|---|
| PyTorch BERT FP32 | 4.796 s | +1,698 MB |
| PyTorch BERT Q8 | 4.536 s | **+368 MB** (−78%) |

BERT를 양자화해도 속도는 거의 빨라지지 않지만, 메모리 사용량은 크게 줄일 수 있음을 확인했습니다.

여기에 더해 속도까지 개선하기 위해 **ONNX Runtime으로 전환**했습니다.

ONNX Runtime은 모델을 로드할 때 [그래프 수준 최적화](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)를 자동으로 적용합니다.

- **Kernel fusion**: 연속된 여러 연산을 하나로 합칩니다. 예를 들어 Conv → BatchNorm → Activation 세 단계를 하나로 묶으면 중간 결과를 메모리에 쓰고 다시 읽는 과정이 사라지므로, 메모리 접근이 줄어 빨라집니다.
- **Constant folding**: 입력과 관계없이 항상 같은 값을 내는 연산을 로드 시점에 미리 계산해 두고, 추론할 때는 그 값을 그대로 써서 속도를 높입니다.
- **불필요한 노드 제거**: 사용하지 않거나, 중복되거나, 의미 없는 연산을 하는 노드를 찾아 제거합니다.

정리하면, ONNX Runtime은 수학적으로 같은 결과를 내면서도 추론에 유리한 형태로 그래프를 재구성해 추론 속도를 높입니다.

Synthesizer는 파라미터가 63 M으로 작아 양자화해도 메모리 이득이 제한적입니다.

또 FP16에서는 SDP 내부의 flow 레이어 (`rational_quadratic_spline`)가 수치적으로 불안정하고, INT8은 Conv1d 중심 구조라 dynamic quantization이 거의 적용되지 않습니다.

그래서 Synthesizer는 양자화 대상에서 제외하고, 대신 ONNX로만 export해 그래프 최적화 이득을 얻었습니다.

### BERT 최적화

양자화가 음질에 영향을 주는지 확인하기 위해, 동일 텍스트·동일 화자로 FP32 · Q8 · Q4 BERT 세 구성의 출력을 비교했습니다 (Synthesizer는 모두 FP32 고정).

> 旅の途中で不思議な街に辿り着きました。少し寄り道していきましょう。
>
> (여행 도중 신비로운 마을에 도착했습니다. 잠시 들러 볼까요.)

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="BERT dtype"
  :defaultIndex="0"
  :samples='[
    { value: "FP32", caption: "원본 baseline", src: "/hayakoe/deep-dive/quantization/fp32_med_ja.wav" },
    { value: "Q8",   caption: "INT8 dynamic quantization", src: "/hayakoe/deep-dive/quantization/q8_med_ja.wav" },
    { value: "Q4",   caption: "INT4 weight-only (MatMulNBits)", src: "/hayakoe/deep-dive/quantization/q4_med_ja.wav" }
  ]'
/>

FP32와 Q8은 직접 들어 봐도 일관되게 구분하기 어려웠습니다.

Q4는 대부분의 구간에서 FP32 · Q8과 유사하지만, 끝부분에서 미세한 차이가 들립니다.

| 구성 | BERT 크기 | RAM (1 화자) |
|---|---|---|
| FP32 | 1,157 MB | 1,599 MB |
| Q8 | 497 MB | 1,079 MB (−33%) |
| Q4 | 394 MB | 958 MB (−40%) |

Q4로 더 양자화해서 얻는 메모리 이득이 음질 손실을 감수할 만큼 크지 않다고 판단해, **기본값으로 Q8을 사용**하기로 했습니다.

### Synthesizer 최적화

BERT가 파라미터의 84%를 차지하므로, BERT를 빠르게 만들면 전체도 빨라질 것처럼 보입니다.

하지만 실제로 BERT와 Synthesizer의 추론 시간을 따로 측정해 보면, **CPU 시간의 대부분을 Synthesizer가 차지**합니다.

다음은 PyTorch FP32로 CPU에서 실측한 결과입니다 (5 회 평균).

| 텍스트 | BERT | Synthesizer | BERT 비중 | Synth 비중 |
|---|---|---|---|---|
| short (1.7 s) | 0.489 s | 0.885 s | 36% | **64%** |
| medium (5.3 s) | 0.602 s | 2.504 s | 19% | **81%** |
| long (7.8 s) | 0.690 s | 3.714 s | 16% | **84%** |
| xlong (30 s) | 1.074 s | 11.410 s | 9% | **91%** |

텍스트가 길어질수록 Synthesizer의 비중이 커집니다.

BERT는 텍스트 길이에 비교적 둔감한 반면, Synthesizer는 생성할 오디오 길이에 비례해 시간이 늘어나기 때문입니다.

실제로 BERT만 Q8 양자화했을 때 전체 추론 시간은 약 5%밖에 줄지 않았습니다.

즉, **속도를 높이려면 Synthesizer 구간을 최적화해야 합니다**.

Synthesizer는 양자화 대신 **ONNX 변환만** 적용했습니다.

- FP16: SDP 내부의 flow 레이어 (`rational_quadratic_spline`)가 부동소수점 오차로 인한 assertion error를 일으킵니다.
- INT8: Conv1d 중심 구조라 dynamic quantization이 거의 적용되지 않습니다 (Q8로 export해도 파일 크기가 FP32와 거의 같습니다).
- 파라미터 수가 63 M으로 작아 양자화의 메모리 이득도 제한적입니다.

대신 ONNX로 변환해 ONNX Runtime에서 실행하므로, 앞서 설명한 그래프 수준 최적화 (kernel fusion · constant folding · 불필요 노드 제거)가 Synthesizer에도 똑같이 적용됩니다.

### ONNX Runtime + `CPUExecutionProvider`

BERT 양자화와 Synthesizer 그래프 최적화는 모두 ONNX Runtime 위에서 동작합니다.

또한 ONNX Runtime은 [intra-op parallelism](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)으로 연산 하나를 여러 CPU 코어에 나눠 처리하므로, 요청이 하나뿐이어도 CPU 전체를 활용할 수 있습니다.

## 개선 효과

### CPU 성능 비교 (배속, 동일 하드웨어)

배속은 오디오 길이 / 추론 시간이며, 값이 클수록 빠릅니다.

| 구성 | short (1.5 s) | medium (8 s) | long (15 s) | xlong (43 s) |
|---|---|---|---|---|
| SBV2 PyTorch FP32 | 1.54× | 2.36× | 1.87× | 1.34× |
| **HayaKoe (Q8 BERT + FP32 ONNX)** | **2.26×** | **3.15×** | **3.99×** | **4.26×** |

PyTorch FP32 대비 속도 향상은 **텍스트 길이에 따라 1.3× ~ 3.2×** 입니다.

측정 스크립트는 [`docs/benchmarks/compare/run.py`](https://github.com/LemonDouble/hayakoe/blob/main/docs/benchmarks/compare/run.py)입니다.

원본 SBV2는 PyPI의 `style-bert-vits2` 2.5.0을 설치해 같은 화자(`jvnv-F1-jp`) · 같은 텍스트로 측정했습니다 (Ryzen 9 3950X · RTX 3080, 5 회 중앙값).

### 메모리 (1 화자 추론 Peak)

| 구성 | RAM |
|---|---|
| SBV2 PyTorch FP32 | 7,737 MB |
| **HayaKoe (Q8 BERT + FP32 ONNX)** | **1,385 MB** (−82%) |
