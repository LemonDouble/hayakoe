# 속도·운율 조절

::: tip 퀵스타트 권장: 일단 `speed`만
대부분의 경우 **`speed` 외의 파라미터는 그대로 두는 쪽이 가장 자연스럽게 들립니다**.

`pitch_scale`이나 `intonation_scale`은 1.0에서 벗어나면 음질도 약간 떨어집니다.

"좀 빠르게/느리게만 하고 싶다"면 `speed` 하나만 조절해 보고, 나머지는 필요할 때 [고급 파라미터](#고급-파라미터) 섹션을 보시면 됩니다.
:::

`generate()`는 말속도·피치·억양·변동성을 조절할 수 있는 키워드 인자 여섯 개를 받습니다.

모두 생략할 수 있으며, 생략한 인자에는 아래에 적힌 기본값이 쓰입니다.

아래 샘플은 모두 같은 문장 ("今日はどんな国に辿り着くのでしょうか。新しい出会いが楽しみです。")을 `tsukuyomi_chan` 화자로, 해당 파라미터만 바꿔서 합성한 결과입니다.

파라미터 동작은 HayaKoe가 포크한 [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)의 `infer()`와 동일합니다.

## `speed` — 말속도

기본값은 `1.0`이고, **작을수록 빠르고 클수록 느립니다**.

내부적으로는 Duration Predictor가 예측한 음소 길이에 `speed`를 그대로 곱하므로, 발음 자체는 잘 유지됩니다.

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="speed"
  :defaultIndex="2"
  :samples='[
    { value: "0.5", caption: "2 배 빠르게 — 극단", src: "/hayakoe/samples/params/speed_0.5.wav" },
    { value: "0.75", caption: "빠르게", src: "/hayakoe/samples/params/speed_0.75.wav" },
    { value: "1.0", caption: "기본", src: "/hayakoe/samples/params/speed_1.0.wav" },
    { value: "1.25", caption: "느리게", src: "/hayakoe/samples/params/speed_1.25.wav" },
    { value: "1.5", caption: "아주 느리게 — 극단", src: "/hayakoe/samples/params/speed_1.5.wav" }
  ]'
/>

0.8보다 낮추면 발음이 뭉개지고, 1.3을 넘기면 "느리다"보다 "늘어진다"에 가까워집니다.

실전에서는 0.9 ~ 1.1 정도가 가장 자연스럽습니다.

```python
speaker.generate(text, speed=0.9)   # 약간 빠르게
speaker.generate(text, speed=1.1)   # 약간 느리게
```

## 고급 파라미터

여기서부터 다루는 설정은 기본값만으로도 충분히 자연스러운 결과가 나오므로, 세밀한 튜닝이 필요할 때만 조절하면 됩니다.

### 전체 요약

| 파라미터           | 기본값 | 권장 범위 | 효과                                                |
| ------------------ | -----: | --------- | --------------------------------------------------- |
| `pitch_scale`      |  `1.0` | 0.95 ~ 1.05 | 음높이 배율.<br>1.0에서 벗어나면 음질이 약간 떨어짐 |
| `intonation_scale` |  `1.0` | 0.8 ~ 1.3   | 억양의 기복.<br>1.0에서 벗어나면 음질이 약간 떨어짐 |
| `sdp_ratio`        |  `0.2` | 0.0 ~ 0.5   | 결정적 DP와 확률적 SDP의 혼합 비율                |
| `noise`            |  `0.6` | 0.3 ~ 0.9   | 음성 변동성 (음색 랜덤성)                            |
| `noise_w`          |  `0.8` | 0.5 ~ 1.2   | 발화 리듬 변동성 (SDP 노이즈)                        |

파라미터는 한 번에 하나씩만 바꿔 보기를 권합니다.

아래 샘플은 차이를 귀로 확인할 수 있도록 일부러 권장 범위 밖의 값까지 넣어 합성했습니다.

### `pitch_scale` — 음높이

`pitch_scale`은 음높이를 전반적으로 올리거나 내리는 단순한 배율입니다.

`1.0`에서 벗어나면 음질이 약간 떨어지므로, **다른 파라미터보다 좁은 범위에서 조절하기를 권합니다**.

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="pitch_scale"
  :defaultIndex="2"
  :samples='[
    { value: "0.8", caption: "많이 낮게 — 극단", src: "/hayakoe/samples/params/pitch_0.8.wav" },
    { value: "0.9", caption: "낮게", src: "/hayakoe/samples/params/pitch_0.9.wav" },
    { value: "1.0", caption: "기본", src: "/hayakoe/samples/params/pitch_1.0.wav" },
    { value: "1.1", caption: "높게", src: "/hayakoe/samples/params/pitch_1.1.wav" },
    { value: "1.2", caption: "많이 높게 — 극단", src: "/hayakoe/samples/params/pitch_1.2.wav" }
  ]'
/>

0.95 ~ 1.05 범위에서는 화자의 정체성이 거의 유지되지만, 극단 값에서는 "다른 사람"처럼 들리거나 음질이 눈에 띄게 떨어집니다.

```python
speaker.generate(text, pitch_scale=1.05)
```

### `intonation_scale` — 억양 기복

`intonation_scale`은 억양 변화의 "폭"을 조절합니다.

`0.0`이면 거의 완전히 단조로운 로봇 톤이 되고, `2.0`이면 과장된 낭독 톤이 됩니다.

`pitch_scale`과 마찬가지로 1.0에서 벗어나면 음질이 약간 떨어집니다.

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="intonation_scale"
  :defaultIndex="2"
  :samples='[
    { value: "0.0", caption: "완전 단조 — 극단", src: "/hayakoe/samples/params/intonation_0.0.wav" },
    { value: "0.5", caption: "평탄", src: "/hayakoe/samples/params/intonation_0.5.wav" },
    { value: "1.0", caption: "기본", src: "/hayakoe/samples/params/intonation_1.0.wav" },
    { value: "1.5", caption: "기복 크게", src: "/hayakoe/samples/params/intonation_1.5.wav" },
    { value: "2.0", caption: "과장 — 극단", src: "/hayakoe/samples/params/intonation_2.0.wav" }
  ]'
/>

실전에서는 0.85 ~ 1.3 정도가 자연스럽습니다.

```python
speaker.generate(text, intonation_scale=1.2)
```

### `sdp_ratio` — 결정적/확률적 길이 예측 혼합

HayaKoe와 Style-Bert-VITS2는 두 종류의 길이 예측기를 함께 씁니다.

- **DP (Deterministic Duration Predictor)**: 같은 텍스트에 대해 항상 같은 길이를 내놓습니다
- **SDP (Stochastic Duration Predictor)**: 호출할 때마다 조금씩 다른 길이를 내놓습니다

`sdp_ratio`는 두 예측기의 혼합 비율로, **`0.0`이면 DP만 쓰고 `1.0`이면 SDP만 씁니다**.

값이 높을수록 문장 안의 리듬 기복이 커지고, 같은 텍스트를 여러 번 합성할 때 발화 길이가 매번 달라집니다.

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="sdp_ratio"
  :defaultIndex="1"
  :samples='[
    { value: "0.0", caption: "DP만 — 항상 같은 길이", src: "/hayakoe/samples/params/sdp_0.0.wav" },
    { value: "0.25", caption: "DP 주도", src: "/hayakoe/samples/params/sdp_0.25.wav" },
    { value: "0.5", caption: "절반", src: "/hayakoe/samples/params/sdp_0.5.wav" },
    { value: "0.75", caption: "SDP 주도", src: "/hayakoe/samples/params/sdp_0.75.wav" },
    { value: "1.0", caption: "SDP만 — 매번 달라짐", src: "/hayakoe/samples/params/sdp_1.0.wav" }
  ]'
/>

재현성이 중요한 서비스 (예: 자막 타이밍 고정)에서는 `0.0`으로 두고, 일회성 생성이라면 `0.2 ~ 0.4`가 자연스럽습니다.

```python
speaker.generate(text, sdp_ratio=0.0)   # 항상 똑같이
```

### `noise` / `noise_w` — 음성 · 리듬 변동성

`noise`와 `noise_w`는 각각 다른 단계에 작용하는 노이즈입니다 (음소 자체의 노이즈가 아닙니다).

- `noise`: 음성 변동성. Flow 단계에서 음색의 전반적 랜덤성을 조절합니다. `sdp_ratio`와 무관하게 항상 영향을 줍니다.
- `noise_w`: 발화 리듬 변동성. SDP (확률적 예측기)에 들어가는 노이즈입니다. `sdp_ratio`가 0이면 영향이 없습니다.

아래 샘플은 나머지 파라미터를 전부 기본값으로 두고, 해당 노이즈 하나만 바꿔서 합성한 결과입니다.

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="noise"
  :defaultIndex="1"
  :samples='[
    { value: "0.3", caption: "작게", src: "/hayakoe/samples/params/noise_0.3.wav" },
    { value: "0.6", caption: "기본", src: "/hayakoe/samples/params/noise_0.6.wav" },
    { value: "0.9", caption: "크게", src: "/hayakoe/samples/params/noise_0.9.wav" }
  ]'
/>

<SpeakerSampleGroup
  badge="つくよみちゃん"
  badgeIcon="/hayakoe/images/speakers/tsukuyomi.png"
  label="noise_w"
  :defaultIndex="1"
  :samples='[
    { value: "0.5", caption: "작게", src: "/hayakoe/samples/params/noise_w_0.5.wav" },
    { value: "0.8", caption: "기본", src: "/hayakoe/samples/params/noise_w_0.8.wav" },
    { value: "1.2", caption: "크게", src: "/hayakoe/samples/params/noise_w_1.2.wav" }
  ]'
/>

대부분의 경우 기본값 (`0.6`, `0.8`)을 그대로 두는 것이 가장 자연스럽습니다.

"자꾸 흔들리는 것 같다" 싶으면 해당 노이즈를 살짝 내리고, "너무 기계적이다" 싶으면 조금 올려 보면 됩니다.

## 스타일 — `style` / `style_weight`

`style`로 감정 스타일을 고르고, `style_weight`로 그 스타일을 얼마나 강하게 적용할지 정합니다.

```python
print(list(speaker.styles))  # 화자가 지원하는 스타일 목록

speaker.generate("本当に嬉しいです。", style="Happy", style_weight=0.5)
```

- `style` 기본값은 `"Neutral"`입니다. 공식 화자 중 JVNV 4 명(`jvnv-*`)은 7 개 스타일(Neutral · Happy · Sad · Angry · Fear · Surprise · Disgust)을, 나머지는 Neutral 하나만 제공합니다.
- `style_weight` 기본값은 `1.0`입니다. `0.0`이면 화자의 평균(Neutral) 스타일, `1.0`이면 고른 스타일을 그대로 적용하고, 그 사이 값은 둘을 섞습니다.

## phoneme 타이밍 — `with_timing`

립싱크처럼 "어느 음소가 언제 발음되는지"가 필요하면 `with_timing=True`를 넘깁니다.

이 옵션은 `generate()`에서만 지원합니다.

```python
audio = speaker.generate("こんにちは。", with_timing=True)

for timing in audio.timings:
    print(timing.phoneme, timing.start, timing.end)  # 초 단위
```

- `audio.timings`는 `PhonemeTiming(phoneme, start, duration)` 리스트이고, 합성에 실제로 쓰인 길이를 그대로 쓰므로 오디오와 정확히 일치합니다.
- `phoneme`은 OpenJTalk 음소 기호(`a`, `k`, `N` 등)이고, `_`는 음소 사이에 끼워 넣는 blank입니다. 입 모양만 필요하다면 모음(`a i u e o`)만 골라 쓰면 됩니다.
- 공식 화자는 CPU · GPU 백엔드 모두 지원합니다. 직접 export한 ONNX 화자는 `durations` 출력을 포함해 내보낸 경우에만 동작하며, 그렇지 않으면 `RuntimeError`가 납니다.
