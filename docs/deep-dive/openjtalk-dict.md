# OpenJTalk 사전 번들링

HayaKoe의 일본어 G2P (발음 변환)는 [pyopenjtalk](https://github.com/LemonDoubleHQ/lemon-pyopenjtalk-prebuilt)에 의존합니다.

원본 pyopenjtalk는 사전을 처음 사용할 때 네트워크에서 내려받습니다.

HayaKoe는 **사전을 wheel 안에 번들링한 fork**를 사용해 이 지연을 없앴습니다.

## 문제점

원본 pyopenjtalk는 `g2p()` 같은 텍스트 처리 함수를 처음 호출할 때 OpenJTalk 일본어 사전 (`open_jtalk_dic_utf_8-1.11`, 약 23 MB)이 로컬에 없으면 **HTTPS로 자동 다운로드**합니다.

한 번 받은 사전은 pyopenjtalk 패키지 디렉터리 안에 풀리므로 이후에는 다시 받지 않습니다.

하지만 Docker 컨테이너는 매번 빈 파일시스템으로 시작하므로 **컨테이너를 올릴 때마다 다운로드가 반복**됩니다.

네트워크가 차단된 환경에서는 첫 텍스트 처리가 실패합니다.

## 구현

자체 fork ([lemon-pyopenjtalk-prebuilt](https://github.com/LemonDoubleHQ/lemon-pyopenjtalk-prebuilt))에서 **wheel을 빌드할 때 사전 파일을 패키지 안에 포함**하도록 수정했습니다.

- 빌드 워크플로우가 `open_jtalk_dic_utf_8-1.11.tar.gz`를 내려받아 압축을 풀고 `pyopenjtalk/` 패키지 안에 배치
- `pyproject.toml`의 `package-data`, `MANIFEST.in`에 사전 포함을 명시

HayaKoe에서는 `pyproject.toml`의 의존성을 `lemon-pyopenjtalk-prebuilt`로 지정하기만 하면 됩니다.

설치한 뒤 패키지 안을 보면 사전이 들어 있는 것을 확인할 수 있습니다.

```
site-packages/pyopenjtalk/
  ├─ open_jtalk_dic_utf_8-1.11/   ← 번들링된 사전
  ├─ openjtalk.cpython-310-x86_64-linux-gnu.so
  └─ __init__.py
```

## 개선 효과

- 첫 사용 시 네트워크 호출 완전히 제거
- 오프라인 · 폐쇄망 환경에서 설치 직후 즉시 동작
- Docker 이미지 빌드 결과가 네트워크 상태와 무관하게 동일
