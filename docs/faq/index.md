# FAQ

자주 묻는 고급 설정 항목을 모았습니다.

## 캐시 경로 바꾸기

기본 캐시 경로(`./hayakoe_cache/`)가 마음에 들지 않는다면, 다음 두 가지 방법으로 바꿀 수 있습니다.

```bash
# 환경변수
export HAYAKOE_CACHE=/var/cache/hayakoe
```

```python
# 코드에서 직접
tts = TTS(cache_dir="/var/cache/hayakoe")
```

HuggingFace · S3 소스는 이 루트 아래에 내려받고, 로컬 소스는 복사 없이 원본 경로를 그대로 읽습니다.

## Private HuggingFace나 S3에서 모델 받기

private HF 레포의 화자를 쓰거나 S3 버킷에 올려 둔 모델을 받으려면, 소스 URI를 지정하면 됩니다.

S3 소스를 쓰려면 extras를 먼저 설치하세요.

```bash
pip install hayakoe[s3]
```

```python
tts = (
    TTS(
        device="cuda",
        bert_source="s3://models/bert",
        hf_token="hf_...",                     # private HF repo 용
        cache_dir="/var/cache/hayakoe",
    )
    .load("my-voice", source="s3://models/voices")
    .prepare()
)
```

S3 호환 엔드포인트 (MinIO, Cloudflare R2 등)는 `AWS_ENDPOINT_URL_S3` 환경변수로 지정하면 됩니다.

## 내부 로그 보기

HayaKoe는 [loguru의 라이브러리 관례](https://loguru.readthedocs.io/en/stable/resources/recipes.html#configuring-loguru-to-be-used-by-a-library-or-an-application)를 따라 기본적으로 내부 로그를 내보내지 않으며, 호스트 앱의 로깅 설정도 바꾸지 않습니다.

모델 다운로드·로드 진행 상황 같은 내부 로그가 필요하면 직접 켜면 됩니다.

```python
from loguru import logger

logger.enable("hayakoe")
```

## 화자를 여러 명 올리면 메모리가 얼마나 더 드나요

BERT는 모든 화자가 공유하므로, 화자를 추가할 때 늘어나는 메모리는 훨씬 가벼운 Synthesizer 분량뿐입니다.

궁금해서 제 로컬 환경에서 벤치마크 스크립트를 직접 돌려 봤습니다.

수치는 하드웨어·OS·torch 버전·ORT 빌드에 따라 달라질 수 있으니, **절댓값보다는 증가 경향**으로만 봐 주세요.

::: info 측정 환경
- CPU: AMD Ryzen 9 3950X (16 코어), WSL2
- GPU: NVIDIA RTX 3080 (10 GB), Driver 610.88
- 소프트웨어: ONNX Runtime 1.23.2, PyTorch 2.11.0 (CUDA 13.0)
- 텍스트: 일본어 두 문장 (문장 경계 포함, 약 50 자)
- 화자: `jvnv-F1-jp`, `jvnv-F2-jp`, `jvnv-M1-jp`, `jvnv-M2-jp`
- 각 시나리오는 별도의 Python 프로세스로 실행 (힙 오염 방지)
:::

### 화자 수에 따른 메모리 (로드만 한 상태)

| 화자 수 | CPU (ONNX) RAM | GPU (PyTorch) RAM | GPU VRAM |
| :------ | -------------: | ----------------: | -------: |
| 1 명    | ≈ 1.1 GB       | ≈ 1.2 GB          | ≈ 1.7 GB |
| 4 명    | ≈ 2.1 GB       | ≈ 1.3 GB          | ≈ 2.5 GB |

화자가 3 명 늘었을 때 증가한 양을 3으로 나누면, 화자 하나당 증가량은 대략 다음과 같습니다.

- **CPU RAM**: 약 +330 MB / 화자
- **GPU VRAM**: 약 +280 MB / 화자

### 4 명을 동시에 돌리면

실제 서비스에서는 여러 화자가 동시에 합성할 수도 있으므로, **순차 4 회**와 **스레드 4 개로 동시** 실행을 따로 측정했습니다 (합성 중 피크 기준).

| 시나리오    | CPU RAM peak | GPU RAM peak | GPU VRAM peak |
| :---------- | -----------: | -----------: | ------------: |
| 1 화자 합성 | ≈ 1.7 GB     | ≈ 2.1 GB     | ≈ 1.7 GB      |
| 4 화자 순차 | ≈ 2.7 GB     | ≈ 2.1 GB     | ≈ 2.7 GB      |
| 4 화자 동시 | ≈ 2.9 GB     | ≈ 2.2 GB     | ≈ 3.1 GB      |

동시에 실행해도 메모리가 4 배로 늘지는 않습니다.

동시 실행은 순차 실행보다 CPU RAM을 약 200 MB, GPU VRAM을 약 400 MB 더 쓰는 데 그칩니다.

### 직접 재현해 보기

레포의 `docs/benchmarks/memory/` 아래에 측정 스크립트가 있습니다.

```bash
# 단일 시나리오
python docs/benchmarks/memory/run_one.py --device cpu --scenario idle4

# 전체 10 시나리오 (CPU/GPU × idle1/idle4/gen1/seq4/conc4) 를 별도 프로세스로
bash docs/benchmarks/memory/run_all.sh
```

- `run_one.py`는 시나리오 하나를 실행하고 결과를 JSON 한 줄로 출력합니다.
- `run_all.sh`는 모든 시나리오를 각각 별도의 Python 프로세스로 실행하고, 결과를 스크립트와 같은 디렉터리의 `results_<timestamp>.jsonl`에 모읍니다.
- RAM은 `psutil`로 50 ms마다 RSS를 폴링해 피크를 기록하고, VRAM은 `torch.cuda.max_memory_allocated()` 값을 그대로 가져옵니다.
- 합성 시나리오(`gen1`, `seq4`, `conc4`)는 워밍업 후 `torch.cuda.reset_peak_memory_stats()`를 호출해, torch.compile 콜드 스타트를 피크에서 제외합니다.

정확한 수치가 필요하다면 본인 환경에서 직접 돌려 보고 비교하는 것이 가장 정확합니다.
