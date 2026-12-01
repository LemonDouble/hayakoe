# Sentence-level Streaming

HayaKoe supports a streaming mode that **synthesizes and delivers audio sentence by sentence, rather than waiting for the entire text to finish**.

This lets you send the first audio chunk quickly in conversational UIs or real-time response scenarios.

## When Should I Use This?

Imagine you are synthesizing multi-sentence text.

`generate()` requires waiting until all sentences are fully synthesized before returning the wav.

For a 15-second audio clip, the user hears nothing until synthesis completes.

In contrast, `stream()` delivers each chunk as soon as the first sentence is ready.

While the first sentence plays, the next sentence can be synthesized, significantly reducing perceived latency.

## Basics — Receiving Chunks Per Sentence

```python
from hayakoe import TTS

tts = TTS().load("jvnv-F1-jp").prepare()
speaker = tts.speakers["jvnv-F1-jp"]

text = "こんにちは。私はイレイナ。旅の魔女です。"

for i, chunk in enumerate(speaker.stream(text)):
    chunk.save(f"chunk_{i:02d}.wav")
```

`speaker.stream()` is a Python generator that yields each sentence as an `AudioResult`.

It is the same type returned by `generate()`, so `.save()`, `.to_bytes()`, and `.data` all work identically.

The example text is split into 3 sentences at `。`, yielding 3 chunks in order.

## Parameters Are Identical to `generate()`

You can use the same [Speed & Prosody Controls](./parameters) parameters like `speed`, `pitch_scale`, `style`, and `intonation_scale`.

```python
for chunk in speaker.stream(text, speed=0.95, style="Happy"):
    chunk.save(...)  # or write directly to an audio device
```

## Silence Between Sentences Is Automatic

Starting from the second chunk, **silence to fill the gap with the previous sentence** is automatically included at the beginning.

This means simply concatenating or playing chunks in order produces the same breathing rhythm as a single `generate()` call.

Both CPU (ONNX) and GPU (PyTorch) use the Duration Predictor to predict sentence boundary pauses in advance and reflect them in each chunk gap.

The ONNX backend runs a separate `duration_predictor.onnx` model, exported alongside the Synthesizer when the speaker is exported to ONNX, as a CPU session.

Both paths apply a minimum floor of 80ms, so even if the predicted value is very short, sentences never sound unnaturally glued together.

::: info What is the Duration Predictor?
Each speaker has their own habits for how long they pause between sentences.

HayaKoe predicts this pause length using a small model trained per speaker.
:::

## Async Version — For Web Servers

For use in async runtimes like FastAPI, use `astream_wav()`. It yields a streaming WAV header once, then raw PCM per sentence — concatenated, they form a single valid WAV stream.

```python
from fastapi.responses import StreamingResponse

@app.post("/tts")
async def tts(text: str):
    return StreamingResponse(speaker.astream_wav(text), media_type="audio/wav")
```

Internally, it pulls each chunk from `stream()` in a separate thread and yields them, so it does not block the event loop. If you need per-sentence `AudioResult` objects, use `astream()` directly.

::: danger Do not concatenate chunk.to_bytes()
`to_bytes()` returns a **complete WAV file** for a single chunk. Concatenating multiple `to_bytes()` outputs produces a broken stream with multiple headers — players will play only the first sentence, or refuse to play at all. Use `stream_wav()` / `astream_wav()` for streaming delivery.
:::

::: info Does not block other requests for the same speaker
`stream()` / `astream()` hold the per-speaker lock only while synthesizing a single sentence.

So even when requests pile up on the same speaker, they take turns sentence by sentence, and consuming chunks slowly or abandoning the generator midway does not block other requests.
:::
