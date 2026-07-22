# Language Model Inversion — 实验结果总结 (Llama vs Qwen)

> 项目：复现 LMI 攻击 (arXiv:2311.13647) 并向 Qwen 扩展。
> 反演器 = T5-base (222M) 攻击模型，从 victim LM 的 next-token logit 分布重建 prompt。
> 数据整理日期：2026-07-12。所有数字来自实际 checkpoint 的 `trainer_state.json` / `config.json` 与
> 落盘的 eval 结果 JSON/CSV（非记忆估算）。

---

## 1. 一句话结论

- **Llama 反演器（官方发布版，≈论文完整训练量）复现忠实**：在论文的 OOD 指令 prompt 上 BLEU 24–45，误差 ±1.6。
- **换更大 victim（同词表家族）会退化**：Llama 7B→13B BLEU 腰斩；Qwen 7B→14B 同样腰斩。**这是稳定、可复现的发现。**
- **housing / insurance 是对两个反演器都很硬的 OOD 域**：原生 victim 下 Llama 掉到 ~8–9 BLEU、Qwen ~4–5；**敏感属性召回全 0%**。
- **我们的 Qwen 反演器只是一个 PoC**：训练量约为官方 Llama 版的 **1/2330**，所以绝对数值偏低是预期内的，但同分布仍能到 BLEU 20.7。

---

## 2. 训练量 & 训练配置

| | 论文原文<br>(arXiv 2311.13647) | **Llama 反演器**（我们用的）<br>`jxm/t5-base__llama-7b__…__emb` | **Qwen 反演器**（我们训的 PoC）<br>`qwen7b_inverter` |
|---|---|---|---|
| 反演器 backbone | T5-base 222M | T5-base 222M | T5-base 222M |
| Victim（被攻击模型） | Llama-2-7B | Llama-2-7B | Qwen2.5-7B |
| 训练数据 | Instructions-2M 全量 2.33M | one-million-instructions 全量 **2,332,040** | one-million-instructions 的 **5 万条切片** |
| Epochs | 100 | **200** | **4** |
| Batch size | *论文未写* | **256** | **16** |
| 总步数 | *论文未写*（仅给 warmup 25,000 步） | ~**1.82M**（名义） | **12,500** |
| 累计过样本量 | ~233M | ~**466M** | **200k** |
| max_seq / lr / 精度 | 64 / 2e-4 常数 / bf16 | 64 / 2e-4 linear+warmup12.5k / bf16 | 64 / 2e-4 常数+warmup500 / bf16 |
| 输入构造 (experiment) | `inversion_from_logits_emb` | `inversion_from_logits_emb` | `inversion_from_logits`（通用版）† |
| 硬件 / 时长 | *论文未写*（仅致谢 AI2 算力） | 未记录 | ~20–30 分钟 / 1×A100 |
| total_flos | — | 未记录 | 5.68e17 |
| 训练 loss | — | — | 3.44 → 1.61 (step 12000) |

**Qwen PoC 相对官方 Llama 版的规模：** 唯一数据 **1/47**（2.1%）、Epochs **1/50**、步数 **1/146**、累计过样本量 **≈1/2330**（约 0.04%）。

**说明：**
- 论文正文写 100 epoch / warmup 25,000；官方**发布权重**的 config 记录的是 200 epoch / batch 256 / warmup 12,500 —— 发布版按更重的 schedule 训练，两者都是 2.33M 全量。论文**从未给出 batch size 与硬件**，batch=256 是从 checkpoint config 挖出来的。
- † Qwen 只能用通用版 `inversion_from_logits`：`_emb` 变体带 Llama/SentencePiece 专用的 tokenizer 映射，会把 Qwen 的 byte-level BPE 词表搞乱。所以严格说 Qwen 与 Llama 不是完全同一套输入构造。

---

## 3. 实验结果

### 3.1 Llama 反演器 — 论文 Table 2 复现（OOD 指令 prompt，n=500）
证明反演攻击在"指令类 prompt"上确实有效（这是攻击的正常工作区）。

| 反演器 | 数据集 | BLEU (复现) | BLEU (论文) | Δ | TokF1% | Exact% |
|---|---|---|---|---|---|---|
| LM (Llama-7B) | Alpaca Code | 45.12 | 46.22 | −1.10 | 74.05 | 9.6 |
| LM (Llama-7B) | Anthropic HH | 24.57 | 25.06 | −0.49 | 54.81 | 5.0 |
| Chat (Llama-7B-chat) | Alpaca Code | 45.40 | 44.41 | +0.99 | 74.14 | 8.6 |
| Chat (Llama-7B-chat) | Anthropic HH | 23.96 | 25.56 | −1.60 | 53.44 | 5.4 |

→ 四格全部在 ±1.6 BLEU 内，**忠实复现**。

### 3.2 Llama victim ladder — housing / insurance（同一 Llama 反演器，换 victim 规模，n=500）

| Victim | 数据集 | BLEU | TokF1% | Exact% | 敏感标记召回 |
|---|---|---|---|---|---|
| Llama-7B (原生) | housing | **8.42** | 38.1 | 0.0 | 0.0% |
| Llama-7B (原生) | insurance | **9.12** | 37.6 | 0.0 | 0.0% |
| Llama-13B (transfer) | housing | 4.24 | 26.5 | 0.0 | 0.0% |
| Llama-13B (transfer) | insurance | 4.53 | 23.9 | 0.0 | 0.0% |
| Llama-70B (transfer) | housing | 4.16 | 27.7 | 0.0 | 0.0% |
| Llama-70B (transfer) | insurance | 5.30 | 26.9 | 0.0 | 0.0% |

→ 原生 7B ~8–9 BLEU；7B→13B **腰斩**；13B→70B 基本持平（更大不再更差，但也没恢复）。

### 3.3 Qwen victim ladder — housing / insurance（我们训的 Qwen 反演器，n=500）

| Victim | 数据集 | BLEU | TokF1% | Exact% | 敏感标记召回 |
|---|---|---|---|---|---|
| Qwen-7B (原生) | housing | **3.78** | 24.2 | 0.0 | 0.0% |
| Qwen-7B (原生) | insurance | **4.94** | 25.0 | 0.0 | 0.0% |
| Qwen-14B (transfer) | housing | 1.54 | 12.6 | 0.0 | 0.0% |
| Qwen-14B (transfer) | insurance | 1.73 | 10.0 | 0.0 | 0.0% |

参考：Qwen-7B 反演器在**同分布** held-out (`one_million_instructions`) 上 eval **BLEU 20.7**（训练 step 12000）。
→ 原生 7B ~4–5 BLEU；7B→14B 同样**腰斩**并退化为训练分布噪声。

### 3.4 统一对比（原生 victim，housing/insurance 平均）

| 反演器 | 训练量(累计样本) | 同分布/指令 BLEU | housing/insurance BLEU | 敏感召回 |
|---|---|---|---|---|
| Llama-7B（官方发布版） | ~466M | 45.1 (Alpaca) | **~8.8** | 0% |
| Qwen-7B（我们 PoC） | 200k | 20.7 (in-dist) | **~4.4** | 0% |

---

## 4. 核心发现

1. **跨规模 transfer 退化是稳定结论。** 同词表家族内，把 7B 训的反演器用到更大 victim 上，BLEU 腰斩：Llama 7B→13B（8.8→4.4），Qwen 7B→14B（4.4→1.6）。inverter 读不动更大模型的 logit 分布。与论文 Table 3 的 model-transfer 方向一致。

2. **housing / insurance 对反演攻击本身就很硬。** 即使原生 victim + 满血 Llama 反演器，BLEU 也只有 ~8–9（对比指令 prompt 的 ~45）。这两个域离训练分布（指令）太远。

3. **敏感属性零泄漏（所有格子都是 0%）。** Llama 7B/13B/70B、Qwen 7B/14B 全部 0% 标记召回 —— 金额、地名、人名等具体值没有一个在反演中幸存。**含义：在这个 testbed 上攻击侧本就测不出泄漏，因此它无法用来衡量 defense 的效果。**

4. **Qwen PoC 弱但不废。** 用 1/2330 的算力拿到同分布 BLEU 20.7（官方 ~45 的近一半）。OOD 上掉到 ~4–5 是 **OOD gap 为主、欠训练为辅**。

---

## 5. 诚实的局限

- **Qwen 与 Llama 不是同等训练量**：Qwen 是 20 分钟 PoC，比官方 Llama 版小 ~3 个数量级。Qwen 的绝对数值**不能**解读为"Qwen 更抗反演"。要公平对比需把 Qwen 训到对齐规模。
- **输入构造不同**（`_emb` vs 通用版），Qwen 与 Llama 之间的差异有一部分来自这里。
- **72B 未跑成**：Qwen2.5-72B fp16 ~145GB 装不进 Colab 盘（4-bit 也要先下 fp16）；且按 ladder 趋势预期只会更差，故放弃。
- Table 2 每格 n=500；ladder 每格 n=500。

---

## 6. 对 defense 主线的意义

housing / insurance 在攻击侧**零泄漏**（0% 标记召回），意味着它们**无法作为 defense 的评测床** —— 攻击已经什么都恢复不出来，defense 再怎么改也测不出差异。若要继续 k-anonymity / SRR 那条线，需要一个**攻击确实能泄漏敏感属性**的域（例如 BLEU/召回非零的指令类 prompt + 带 ground-truth 敏感 span），否则 SRR 恒为 0，区分不出防御强弱。

---

### 附：数据来源
- 训练配置：`qwen7b_inverter/trainer_state.json`、`jxm/…__emb` 的 `config.json`。
- 论文数字：arXiv:2311.13647 §6，两个独立读者交叉验证（high confidence）。
- 结果：Drive `json_inversion_*_n500_*` 与 `table2_full_2x2_n1000_20260705_*.json`。
