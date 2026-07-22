# Training a Qwen2.5 LMI Inverter — Plan

Goal: extend the Language Model Inversion attack (arXiv:2311.13647) to **Qwen2.5** by training a new
T5-base inverter for a Qwen victim, then transfer across Qwen sizes. Source of truth:
`vec2text` (`/Users/xuqiluo/PycharmProjects/vec2text_src`). Eval harness:
`colab_json_inversion.ipynb`.

## 0. CRITICAL — Qwen2.5 is TWO vocab families, not one (verified from HF configs)

The inverter's tensor shapes are built from `config.vocab_size`, and Qwen2.5 sizes differ:

| Model | `config.vocab_size` | padded logit width | num_repeat_tokens |
|---|---|---|---|
| Qwen2.5-0.5B / 1.5B / 3B | **151936** | 152064 | **198** |
| Qwen2.5-7B / 14B / 32B / 72B | **152064** | 152832 | **199** |

(arithmetic per `inversion_from_logits.py:37-43`, T5 hidden h=768.)

Consequence: an inverter transfers **only within its vocab family**. Cross-family = a hard tensor-shape
crash, not soft accuracy loss. **To attack 14B/72B you must train on Qwen2.5-7B** (cheapest 152064-vocab
victim), NOT on 1.5B. Train on 1.5B only to validate the pipeline / attack 0.5B/3B.

## 1. TL;DR

- It's a **training job**, not a notebook tweak. The notebook is only the eval/transfer harness.
- One **mandatory** code patch (Qwen branch in `load_embedder_and_tokenizer`); the rest of the inverter
  is already vocab-generic if you use experiment `inversion_from_logits` (NOT `_emb`).
- PoC (small slice, few epochs) ≈ **20–40 min** on 1×A100. Full faithful run ≈ **~50–135 A100-days**
  (multi-GPU / fewer-epochs territory).
- The corrector (round-2/3 refinement) is **optional and currently broken** — skip it for a first result.

## 2. Prerequisites

- **Data:** `wentingzhao/one-million-instructions` (`--dataset_name one_million_instructions`), public, ~2.33M prompts, no auth.
- **Victim:** `Qwen/Qwen2.5-7B` (ships the transferable inverter) and/or `Qwen/Qwen2.5-1.5B` (cheap PoC). **Public — not gated** (unlike Llama). Loads as native `Qwen2ForCausalLM`, **no `trust_remote_code`**.
- **Inverter backbone:** `t5-base` (222M).
- **GPU:** PoC fits 1×A100-40GB (Qwen-7B ~15GB fp16 + T5 + optimizer; `--mock_embedder 1` evicts the victim after precompute).
- **transformers:** pin to the **4.38.x** line you used for Table 2 (Qwen2 needs ≥4.37). Do NOT run 5.x.

## 3. Required code changes (ordered patch list)

### (a) MANDATORY — add a Qwen branch to `load_embedder_and_tokenizer` (`model_utils.py`)
Qwen currently falls through to the final `else` (`model_utils.py:253-256`) → `AutoModel` (no `.logits`)
→ fails the CausalLM assert (`inversion_from_logits.py:29-31`). Insert **before** the `else`:

```python
elif name.startswith("Qwen/") or name.startswith("qwen"):
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[torch_dtype]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, **model_kwargs, torch_dtype=dtype, **kwargs,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # LOAD-BEARING (see below)
```

- `AutoModelForCausalLM` → gives `.logits` and satisfies the assert.
- **`padding_side="right"` is not cosmetic:** `_process_embedder_output` picks the last real token via
  `logits[arange(B), attention_mask.sum(1)-1]` (`inversion_from_logits.py:161`), which assumes right
  padding. Left padding → inverts a pad position → silent garbage, no crash.

### (b) Use experiment `inversion_from_logits`, NOT `inversion_from_logits_emb`
The plain `InversionFromLogitsModel` is fully vocab-generic — it derives `num_zeros_to_add` /
`num_repeat_tokens` / `unigram` width from `self.embedder.config.vocab_size` (`inversion_from_logits.py:37-61`);
**no 32000/32256/32768 constants to patch.** The `_emb` variant adds a Llama/SentencePiece-specific
`get_tokenizer_mapping` (`tokenize_data.py:141-167`, does `k.replace("▁"," ")`) that silently mis-maps
Qwen's byte-level BPE and destroys the signal. Only use `_emb` if you first rewrite the mapping for BPE.

### (c) No other inverter constants to change (verified — nothing hardcoded to Llama in `inversion_from_logits.py`).

### (d) OPTIONAL — corrector (`corrector_encoder_from_logits.py`): only if you later train round-2/3.
Hardcodes `embedder_dim=768`, `num_zeros_to_add=512`, `num_repeat_tokens=42`, and `embedding[:, :32256]`
(lines 22-26, 111-114) → must be Qwen-derived (199×768=152832). Also reads an undefined `self.unigram`
(:107, init commented at :29-30) → `AttributeError` for any vocab. Defer entirely for a first result.

## 4. Data pipeline — precompute vs on-the-fly

Each stored "embedding" = the victim's **last-token log-softmax over the full vocab** (~152k floats)
zero-padded (`inversion_from_logits.py:155-192`). Storage:

| Slice | fp32 | fp16 |
|---|---|---|
| 2.33M (full) | ~1.4 TB | ~0.7 TB |
| 100k | ~61 GB | ~30 GB |
| 50k | ~30 GB | ~15 GB |

- **Full run must use on-the-fly** (`--use_frozen_embeddings_as_input 0`): one Qwen forward per step,
  victim stays resident on GPU (needs A100-80GB or offload). 1.4 TB precompute is infeasible.
- **PoC uses precompute** on a small slice (`--use_less_data 50000` → ~30 GB fp32, `experiments.py:386-389`),
  reused across epochs. `--mock_embedder 1` frees the victim from GPU after precompute.
- Keep the embedding cache on local `/content` (set `HF_DATASETS_CACHE=/content/...`), checkpoint only the
  T5 model to Drive (`--output_dir` on Drive). Don't persist the 30 GB cache to Drive.

## 5. Two recipes

### (a) MINIMAL-VIABLE PoC (<1 hr on 1×A100)
Victim = `Qwen/Qwen2.5-7B` for the real ladder (or `Qwen/Qwen2.5-1.5B` just to validate).

```bash
python vec2text/run.py \
  --experiment inversion_from_logits \
  --dataset_name one_million_instructions \
  --model_name_or_path t5-base \
  --embedder_model_name Qwen/Qwen2.5-7B \
  --use_less_data 50000 \
  --use_frozen_embeddings_as_input 1 \
  --mock_embedder 1 \
  --max_seq_length 64 \
  --num_train_epochs 4 \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 16 \
  --learning_rate 2e-4 \
  --lr_scheduler_type constant_with_warmup \
  --warmup_steps 500 \
  --eval_steps 1000 \
  --max_eval_samples 500 \
  --bf16 1 --embedder_torch_dtype bfloat16 \
  --use_wandb 0 \
  --output_dir ./saves/qwen7b_inverter_poc
```
50000/16 × 4 = 12,500 steps ≈ ~21 min train + ~10–20 min one-time precompute. Weak-but-non-trivial result.

### (b) FULL run (multi-day / multi-GPU)
```bash
python vec2text/run.py \
  --experiment inversion_from_logits \
  --dataset_name one_million_instructions \
  --model_name_or_path t5-base \
  --embedder_model_name Qwen/Qwen2.5-7B \
  --use_frozen_embeddings_as_input 0 \
  --max_seq_length 128 --num_train_epochs 100 \
  --per_device_train_batch_size 16 \
  --learning_rate 2e-4 --lr_scheduler_type constant_with_warmup --warmup_steps 100000 \
  --bf16 1 --embedder_torch_dtype bfloat16 \
  --output_dir ./saves/qwen7b_inverter_full
```
~14.6M steps → ~50–135 A100-days single-GPU. Data-parallel it or cut epochs / use_less_data for a "medium" run.

## 6. After training — plug into the eval ladder

- Set `JSON_ALIAS` (notebook §6) to the new checkpoint (HF repo id or Drive path `./saves/qwen7b_inverter_full`).
  The saved config records `experiment=inversion_from_logits` + `embedder_model_name=Qwen/Qwen2.5-7B`, so the
  harness rebuilds the right model and `NATIVE_VICTIM` = Qwen-7B automatically.
- **Add the Qwen branch from §3(a) to the notebook's `model_utils.py` patch cell too** (used by
  `load_embedder_and_tokenizer` during the ladder swap).
- Ladder (stay in the 152064 family):
  ```python
  JSON_ALIAS = './saves/qwen7b_inverter_full'
  JSON_VICTIM_LADDER = [None, 'Qwen/Qwen2.5-14B', 'Qwen/Qwen2.5-72B']  # 72B needs bitsandbytes + A100 80GB
  ```
  Do NOT mix 0.5B/1.5B/3B with a 7B-trained inverter (vocab-family shape crash, §0).

## 7. Risks & honest expectations

- **Vocab-family mismatch (§0)** — the biggest trap; train on the family you want to attack.
- **Weak OOD result likely** — cross-size transfer is OOD in the logit distribution; expect degradation with size (consistent with our Llama Table-2 / victim-ladder findings).
- **`padding_side="right"`** — forget it and you invert pad positions (silent nonsense).
- **`inversion_from_logits` (plain), not `_emb`** — `_emb` corrupts Qwen via the Llama tokenizer_mapping.
- **Corrector optional/broken** — the zero-step inverter already emits text.
- **transformers 4.38.x**, Qwen2 ≥4.37, no trust_remote_code.
