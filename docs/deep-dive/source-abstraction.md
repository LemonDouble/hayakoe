# Source 추상화 (HF · S3 · 로컬)

Source는 화자 모델과 BERT 파일이 어디에 있든 **URI만 바꾸면 동일한 API로 로드**할 수 있게 만든 추상화 계층입니다.

## 왜 필요한가

화자 모델을 불러오는 소스는 상황에 따라 다릅니다.

- 공개 기본 화자는 **HuggingFace 레포** (`hf://lemondouble/hayakoe`)
- 직접 학습한 화자는 **private HF 레포 · S3 · 로컬 디렉터리** 등

소스마다 다운로드 코드를 분기 처리하면 엔진 본체가 비대해지고, 캐시 경로가 중복되는 문제가 생깁니다.

## 구현

### Source 인터페이스

모든 소스는 **"prefix 단위로 파일을 로컬에 준비하고 그 경로를 반환한다"** 는 공통 인터페이스를 구현합니다.

원격 소스(HF · S3)는 캐시에 내려받은 경로를, 로컬 소스는 원본 경로를 반환합니다.

```python
class Source(Protocol):
    def fetch(self, prefix: str) -> Path:
        """prefix/ 아래 모든 파일을 캐시에 받고 로컬 경로를 반환."""
        ...

    def upload(self, prefix: str, local_dir: Path) -> None:
        """local_dir 내용을 prefix/ 아래로 업로드 (배포용)."""
        ...
```

`fetch()`는 모델을 로드할 때, `upload()`는 CLI의 `publish` (모델 배포)를 실행할 때 쓰입니다.

### 구현체

| URI 스킴 | 구현 | 동작 |
|---|---|---|
| `hf://user/repo[@revision]` | `HFSource` | `huggingface_hub.snapshot_download()`로 다운로드<br>`HF_TOKEN` 환경변수 또는 `hf_token` 파라미터로 private 레포 접근 가능 |
| `s3://bucket/prefix` | `S3Source` | `boto3` 기반<br>`AWS_ENDPOINT_URL_S3` 환경변수로 S3 호환 엔드포인트 (R2 · MinIO 등) 지원 |
| `file:///abs/path` 또는 `/abs/path` | `LocalSource` | 로컬 디렉터리를 그대로 사용<br>다운로드 없음 |

### URI 자동 라우팅

`TTS().load()`에 URI만 넘기면 스킴에 맞는 Source가 자동으로 선택됩니다.

```python
# HuggingFace (기본값)
tts.load("jvnv-F1-jp")

# HuggingFace — private 레포
tts.load("jvnv-F1-jp", source="hf://myorg/my-voices")

# S3
tts.load("jvnv-F1-jp", source="s3://my-bucket/voices")

# 로컬
tts.load("jvnv-F1-jp", source="/data/models")
```

HuggingFace 웹 URL (`https://huggingface.co/user/repo`)을 넘겨도 `hf://` 형태로 자동 정규화해 받아들입니다.

### 캐시

HF · S3 소스에서 받은 파일은 같은 캐시 루트 아래에 저장됩니다.

로컬 소스는 캐시에 복사하지 않고 원본 경로를 그대로 반환합니다.

캐시 경로는 `HAYAKOE_CACHE` 환경변수로 지정할 수 있고, 지정하지 않으면 `$CWD/hayakoe_cache`를 씁니다.

캐시 정책은 단순합니다.

끝까지 받은 적이 있는 화자·BERT 파일은 네트워크 없이 재사용하고, 없거나 받다 만 상태라면 새로 다운로드합니다.

### BERT 소스 분리

화자 모델과 BERT 모델의 소스를 **별도로 지정**할 수 있습니다.

```python
TTS(
    device="cpu",
    bert_source="hf://lemondouble/hayakoe",  # BERT 는 공식 레포에서
).load(
    "custom-speaker",
    source="/data/my-models",                 # 화자는 로컬에서
).prepare()
```

기본값은 둘 다 `hf://lemondouble/hayakoe`입니다.

## 개선 효과

- 엔진 본체에서 스토리지별 분기 코드를 없앴습니다.
- 새 스토리지를 추가하려면 `Source` 프로토콜을 구현한 클래스를 작성하고, `parse_source()`에 해당 URI 스킴 분기를 추가하면 됩니다.
- CLI의 `publish` 명령도 동일한 추상화를 역방향 (`upload`)으로 사용합니다.
