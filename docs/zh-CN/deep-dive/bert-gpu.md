# BERT GPU 保持 & 批量推理

GPU 路径中有两个主要优化点。

- **消除原版 SBV2 不必要的 CPU 转换**,将 BERT 输出保持为 GPU 张量
- **将多句打包为批次,减少 BERT 和 Synthesizer 的调用次数**,从而减少 kernel launch overhead(每次向 GPU 请求运算时产生的固定成本)

## 为什么是问题

原版 SBV2 只按换行切分合成(默认 `line_split=True`),因此不含换行的文本会 **整体一次性合成**。

这种情况下 BERT 也只调用 1 次,不需要批量化。

HayaKoe 为了 prosody(韵律)稳定性引入了 **按标点句子分割**,由此产生了 BERT 和 Synthesizer 按句子数重复调用的新问题。

### BERT 输出的不必要 CPU 转换

原版 SBV2 的 BERT feature 提取代码中有以下部分。

```python
# 原版 SBV2 (style_bert_vits2/nlp/japanese/bert_feature.py)
res = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()
```

BERT 在 GPU 上 forward 后,对输出张量调用 `.cpu()` **每次都转到 CPU**。

此输出之后传递给 Synthesizer,而 Synthesizer 在 GPU 上运行所以又要转回 GPU。

结果每个句子都产生 **GPU → CPU → GPU 往返**,这个不必要的往返本身就成为瓶颈。

### 逐句单独调用

多句分割后对每个句子单独调用 BERT 和 Synthesizer 时,GPU kernel launch 按句子数重复。

kernel launch 是每次向 GPU 请求运算时产生的固定成本。

句子短时实际计算时间比 launch overhead 占比小,随句子数累积效率低下。

## 实现

### 移除 `.cpu()` — 保持 GPU 张量

移除原版的 `.cpu()` 调用,使 BERT 输出作为 GPU 张量直接传递给 Synthesizer。

```python
# 原版 SBV2
res = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()    # GPU → CPU

# HayaKoe
res = model(**inputs).last_hidden_state[0].float()           # 保持 GPU
```

BERT 模型本身也在 `prepare()` 时加载到 GPU,直到推理结束保持不变。

原版加载全部 24 层和 MLM head 后,只使用第 22 层的输出(`hidden_states[-3]`)。HayaKoe 从一开始就只加载到第 22 层,通过 `last_hidden_state` 得到相同的值,因此省去了多余的 2 层和 MLM head 所占的 VRAM(约 100 MB)和运算。

BERT 模型作为 **全局单例** 管理,加载多个说话人时 BERT 也只加载一次,所有说话人共享。

### 多句 BERT 批量化

HayaKoe 使用的 BERT (DeBERTa) 是 HuggingFace Transformer 模型,天然支持 batch 输入。

利用此特性,多句合成时不逐句调用 BERT,而是 **将所有句子打包为一个批次 1 次处理**。

将多个句子一起送入 tokenizer 制作 padding 后的批次输入,BERT **仅 forward 1 次**。

ONNX 路径中也实现了相同的批量逻辑。

### 多句 Synthesizer 批量化

GPU 路径中 Synthesizer 也会 **每次最多 4 句 padding 后一次性** 合成。

- 从批量结果中按每个句子的有效帧数截取使用,因此 padding 不会混入音频。
- 句子间的 pause 和 phoneme 时间信息按与逐句合成相同的方式计算。
- 批量 VRAM 与句子数 × 最长句子长度成正比,因此设置了句子数上限,使长文本时 VRAM 也不会无限增长。
- padding 后的矩阵乘法的 TF32 舍入与逐句合成略有不同,即使输入相同,部分句子长度也可能相差 ±1 帧(约 12 ms)。

CPU (ONNX) 路径出于与下文 BERT 实验相同的原因,保持逐句合成。

## 改善效果

### GPU 批量推理速度

同一硬件上 **顺序 (sequential) vs 批量 (batched)** 对比(5 次平均)。

| 句子数 | 顺序 | 批量 | 速度提升 |
|---|---|---|---|
| 2 | 0.447 s | 0.364 s | **1.23x** |
| 4 | 0.812 s | 0.566 s | **1.43x** |
| 8 | 1.598 s | 1.121 s | **1.43x** |
| 16 | 2.972 s | 2.264 s | **1.31x** |

kernel launch overhead 合并为 1 次的效果,带来 +23% ~ +43% 的速度提升。

### GPU 内存

确认批量化是否额外消耗内存。

| 句子数 | 顺序 peak | 批量 peak | 差异 |
|---|---|---|---|
| 2 | 1,662.2 MB | 1,661.9 MB | -0.3 MB |
| 4 | 1,661.8 MB | 1,662.2 MB | +0.4 MB |
| 8 | 1,697.7 MB | 1,699.0 MB | +1.3 MB |
| 16 | 1,934.3 MB | 1,934.3 MB | 0 MB |

顺序和批量间差异 **在 1.3 MB 以内**,实质上相同。

### GPU Synthesizer 批量速度

使用 `docs/benchmarks/compare/run.py` 对比了 Synthesizer 批量化前后(RTX 3080,5 次中位数)。

| 文本 | 句子数 | 逐句合成 | 批量合成 | 速度提升 |
|---|---|---|---|---|
| 中等(约 8 秒) | 2 | 0.443 s | 0.292 s | **1.52x** |
| 长(约 15 秒) | 3 | 0.523 s | 0.359 s | **1.46x** |
| 超长(约 43 秒) | 9 | 1.421 s | 0.835 s | **1.70x** |

综合考虑速度和 VRAM,将批量大小定为 4(以 9 句文本为准)。

| 批量大小 | 合成时间 | VRAM peak |
|---|---|---|
| 1(逐句) | 1,381 ms | 1,679 MB |
| 2 | 952 ms | 1,810 MB |
| 4 | 746 ms | 2,163 MB |
| 8 | 682 ms | 2,823 MB |

从 4 增加到 8 约快 9%,但 VRAM 多占用 660 MB。

### CPU 上无效果

在 CPU (ONNX) 上重复 BERT 批量实验,批量化效果几乎不出现。

| 句子数 | 顺序 | 批量 | 速度差异 |
|---|---|---|---|
| 2 | 2.566 s | 2.564 s | 1.00x |
| 4 | 5.464 s | 4.855 s | 1.13x |
| 8 | 10.647 s | 11.783 s | 0.90x |
| 16 | 24.559 s | 24.195 s | 1.01x |

ONNX Runtime 的图优化已经足够强,Python 层面的 dispatch overhead 不是瓶颈,批量时的 padding overhead 抵消了收益。

GPU 上保持批量化,CPU 上收益·损失都不大,为了后端间代码统一保持相同路径。
