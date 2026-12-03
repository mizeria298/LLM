# nanochat improvements missing from train_tiny_llama.py

What [nanochat](../resources/nanochat) (commit `92d63d4`) does that [train_tiny_llama.py](train_tiny_llama.py) doesn't.
Text in *italics* is a result measured in nanochat's own [experiment log](../resources/nanochat/dev/LOG.md) or
[leaderboard](../resources/nanochat/dev/LEADERBOARD.md). nanochat tunes all of these jointly at ~d12–d24 scale, so
adopting one on its own may not reproduce the gain.

Each point has its own section below; deep-dive findings go under that point.

| # | Improvement | Area | Status |
|---|-------------|------|--------|
| 1 | ClimbMix instead of FineWeb-Edu | data | decided: stay with FineWeb-Edu |
| 2 | Muon for matrices + per-group AdamW | optimizer | deep dive done; experiment proposed |
| 3 | Value embeddings (gated, alternating layers) | architecture | decided: skip (none of A–D) |
| 4 | Per-layer residual scalars (resid_λ, x0_λ) | architecture | deep dive done; decision pending |
| 5 | Smear + backout | architecture | todo |
| 6 | Modern block (RoPE, QK-norm, RMSNorm, no bias, ReLU², untied, softcap) | architecture | todo |
| 7 | Head dim 128, width = depth × 64 | architecture | todo |
| 8 | Sliding window attention (SSSL) | architecture | todo |
| 9 | Initialization scheme | architecture | todo |
| 10 | BOS-aligned best-fit packing | data | todo |
| 11 | Own 32K tokenizer | data | todo |
| 12 | Overlapped data loading (pinned memory, prefetch) | data | todo |
| 13 | Warmup / constant / linear warmdown LR schedule | training | todo |
| 14 | Scaling-law run sizing | training | todo |
| 15 | Distributed optimizer instead of DDP (ZeRO-2) | systems | todo |
| 16 | Explicit precision instead of autocast | systems | todo |
| 17 | No gradient clipping | training | todo |
| 18 | GC freeze, expandable segments, meta-device init | systems | todo |
| 19 | Resumable checkpoints | robustness | todo |
| 20 | CORE metric | eval | todo |
| 21 | Validation in bits per byte, more eval tokens | eval | todo |
| 22 | Evaluate after the final step | eval | todo |
| 23 | MFU / ETA / smoothed-loss logging, CLI overrides | logging | todo |

**Not applicable / skip:** FP8 training needs H100 or newer (our A100s are sm80). Tried by nanochat with negative
results: SwiGLU, MoE, multi-token prediction, per-document attention masking, DyT, batch-size ramp, EMA/SWA, partial
RoPE, attention gates.

**Already on par:** vocab padding, `torch.compile`, TF32, flash attention via SDPA. We reshuffle data every epoch;
nanochat doesn't, and its leaderboard notes its fixed shard order is one of the "unlucky" ones.

---

## Data

### 1. ClimbMix instead of FineWeb-Edu

nanochat pretrains on ClimbMix ([dataset.py](../resources/nanochat/nanochat/dataset.py)); we use FineWeb-Edu 10B.
*"By far the single biggest improvement": time to GPT-2 went from 2h46m to 2h01m (−27%), and a smaller model was enough.*

Deep dive: see [ClimbMix vs FineWeb-Edu](#deep-dive-1-climbmix-vs-fineweb-edu) at the end of this file.

### 10. BOS-aligned best-fit packing

Every row starts at a document start, filled by best-fit packing that crops instead of padding
([dataloader.py:74-161](../resources/nanochat/nanochat/dataloader.py#L74-L161)). We stream tokens, so rows start
mid-document. Our shards already begin every document with EOT, which can play nanochat's BOS role. Cost: ~35% of
tokens are cropped at T=2048, and nanochat itself recommends the plain stream when data is limited (we have 10B).

### 11. Own 32K tokenizer

32K-vocab BPE trained on the pretraining data, digits split into groups of at most 2
([tokenizer.py:26](../resources/nanochat/nanochat/tokenizer.py#L26)). We use GPT-2's 50K vocab (~38M of our 124M
parameters are embeddings). *The 2-digit split gave 0.965 vs 0.972 bpb.* Requires re-tokenizing the data.

### 12. Overlapped data loading

Pinned CPU buffer, one non-blocking host-to-device copy, and the next batch fetched while the GPU computes
([base_train.py:518](../resources/nanochat/scripts/base_train.py#L518)). We do synchronous `.to(device)` calls.

## Optimizer and training

### 2. Muon for matrices + per-group AdamW

Muon for all 2D weight matrices, AdamW for embeddings, lm_head and scalars
([optim.py:111-180](../resources/nanochat/nanochat/optim.py#L111-L180),
[gpt.py:419-457](../resources/nanochat/nanochat/gpt.py#L419-L457)). We use one AdamW at lr 6e-4. Muon includes:

- Polar Express orthogonalization (*"in the noise"*)
- NorMuon variance reduction (*"very small" gain*), MuonEq, Muon+
- cautious weight decay: decay only where the update agrees in sign with the weight (*"solid improvements"*)
- weight decay cosine-scheduled to 0; momentum scheduled 0.85 → 0.97 → 0.90
  ([base_train.py:371-386](../resources/nanochat/scripts/base_train.py#L371-L386))

AdamW groups have their own learning rates and betas, scaled ∝ 1/√(d_model/768).

Deep dive: see [Muon vs AdamW](#deep-dive-2-muon-vs-adamw) at the end of this file.

### 13. Warmup / constant / linear warmdown LR schedule

40 warmup steps, constant, then linear warmdown over the last 65% to 5%
([base_train.py:360-369](../resources/nanochat/scripts/base_train.py#L360-L369)). We use 715 warmup steps + cosine to 10%.

### 14. Scaling-law run sizing

Training horizon from a tokens:params target, batch size from B ∝ D^0.383, learning rate and weight decay rescaled for
the batch size ([base_train.py:260-304](../resources/nanochat/scripts/base_train.py#L260-L304)). At our model size this
rule gives our 2^19 batch, but we train ~400 tokens/param (5 epochs × ~9.9B ÷ 124M) vs nanochat's ~8–12.

### 17. No gradient clipping

*Grad norm never exceeded 1.0, so clipping was inactive and cost ~2% throughput.* Measured with nanochat's
architecture and Muon; keep ours until measured.

## Architecture ([gpt.py](../resources/nanochat/nanochat/gpt.py))

### 3. Value embeddings

A second embedding table added to the attention values on every other layer, gated per head
([gpt.py:93-97](../resources/nanochat/nanochat/gpt.py#L93-L97), [189-192](../resources/nanochat/nanochat/gpt.py#L189-L192)).
*"The models love value embeddings": wins on steps, FLOPs and wall clock; the best tokens:params ratio halved.*

Deep dive: see [Value embeddings](#deep-dive-3-value-embeddings) at the end of this file.

### 4. Per-layer residual scalars

`x = resid_λ[i]·x + x0_λ[i]·x0` ([gpt.py:178-183](../resources/nanochat/nanochat/gpt.py#L178-L183),
[500](../resources/nanochat/nanochat/gpt.py#L500)). *−0.004 to −0.010 val bpb at every tested depth, ~zero compute.*

Deep dive: see [Per-layer residual scalars](#deep-dive-4-per-layer-residual-scalars) at the end of this file.

### 5. Smear + backout

Smear mixes the previous token's embedding into each position (bigram-like input); backout subtracts a mid-network
activation before the final norm ([gpt.py:475-507](../resources/nanochat/nanochat/gpt.py#L475-L507)).
*Both failed when tried by hand; a reworked version was part of Run 6 (1.80h → 1.65h).* Complicates inference.

### 6. Modern transformer block

RoPE (base 100k) instead of learned positions; QK-norm (×1.2); RMSNorm without learnable parameters, also after the
token embedding; no biases; ReLU² MLP (*SwiGLU tested worse*); untied embeddings; logits soft-capped with 15·tanh(x/15)
in fp32.

### 7. Head dim 128, width = depth × 64

We use 64-dim heads. *"Head dim definitely prefers to be 128."*

### 8. Sliding window attention

Pattern SSSL: three quarter-context layers per full-context layer, last layer always full
([gpt.py:287-314](../resources/nanochat/nanochat/gpt.py#L287-L314)). Needs Flash Attention 3; PyTorch SDPA has no
efficient sliding window. [flash_attention.py:23-46](../resources/nanochat/nanochat/flash_attention.py#L23-L46) tries an
FA3 kernel for A100 (sm80). *FA3 alone gave +9% tokens/s on H100.*

### 9. Initialization scheme

Zeroed output projections, uniform init with std 1/√n_embd (0.4× for the MLP input), lm_head std 0.001, per-layer
starting values for the residual scalars ([gpt.py:203-268](../resources/nanochat/nanochat/gpt.py#L203-L268)). We use
GPT-2's normal(0.02) with depth scaling.

## Systems

### 15. Distributed optimizer instead of DDP

No DDP wrapper: gradients are synced inside the optimizer, its state is sharded across GPUs (ZeRO-2), communication
overlaps compute ([optim.py:184-259](../resources/nanochat/nanochat/optim.py#L184-L259)). Optimizer steps are compiled
and fused, with hyperparameters held in 0-D tensors so changing them doesn't recompile.

### 16. Explicit precision instead of autocast

fp32 master weights, a `Linear` that casts weights to bf16, embeddings stored in bf16
([gpt.py:45-50](../resources/nanochat/nanochat/gpt.py#L45-L50)). For control, not speed.

### 18. GC freeze, expandable segments, meta-device init

Python GC frozen and disabled after the first step (*~500ms pauses*,
[base_train.py:586-594](../resources/nanochat/scripts/base_train.py#L586-L594)); `expandable_segments`;
`torch.compile(dynamic=False)`; model built on the meta device so weights are allocated and initialized once.

## Evaluation, logging, robustness

### 19. Resumable checkpoints

Model + per-rank optimizer shard + JSON metadata including data-loader position and loop state; `--resume-from-step`,
`--save-every` ([checkpoint_manager.py:41-73](../resources/nanochat/nanochat/checkpoint_manager.py#L41-L73),
[base_train.py:153-162](../resources/nanochat/scripts/base_train.py#L153-L162)). We checkpoint only at epoch ends and
can't resume.

### 20. CORE metric

22 tasks from the DCLM paper, including HellaSwag. We evaluate HellaSwag only.

### 21. Validation in bits per byte, more eval tokens

Tokenizer-independent ([loss_eval.py](../resources/nanochat/nanochat/loss_eval.py)), needed to compare runs across
tokenizers (point 11). ~42M eval tokens vs our ~5M on 8 GPUs.

### 22. Evaluate after the final step

The loop runs one extra iteration ([base_train.py:417](../resources/nanochat/scripts/base_train.py#L417)). We evaluate
before the last training step, so the final model is never evaluated.

### 23. Logging and CLI

MFU, FLOPs per token, smoothed train loss, ETA, training time excluding evals, peak memory, wandb. Samples are greedy
completions of factual prompts. All settings overridable from the command line.

---

## Deep dive 1: ClimbMix vs FineWeb-Edu

**Decision (2026-11-25): stay with FineWeb-Edu.**

**Bottom line.** ClimbMix gave nanochat its largest single speedup, and it fits our pipeline as is (GPT-2 tokenizer,
plain text). But it is licensed for non-commercial research only, its mixture was tuned to maximize HellaSwag (our
only downstream eval), and about half of its documents end with an appended Q&A pair. A switch should be judged on
more than HellaSwag.

### At a glance

| | FineWeb-Edu (we use) | ClimbMix (nanochat uses) |
|---|---|---|
| Made by | Hugging Face, 2024 | NVIDIA, 2025 (CLIMB paper) |
| Size | 1.3T tokens; we use the 10B `sample-10BT` subset | 400B tokens |
| Built from | Common Crawl 2013–2025, English only | Nemotron-CC + SmolLM-Corpus (which itself contains a deduplicated FineWeb-Edu) |
| Selection | One classifier: educational value ≥ 3 of 5 | Topic clusters + quality/educational/informational/ad classifiers + searched cluster weights |
| Tuned toward | "Grade-school and middle-school level knowledge" | Best PIQA, ARC-Easy and HellaSwag validation scores |
| License | ODC-By 1.0 (commercial use allowed, with attribution) | CC BY-NC 4.0, "for research and development only" |
| Distributed as | Text | GPT-2 tokens (NVIDIA); shuffled text parquet (nanochat's copy) |

### How each was built

**FineWeb-Edu.** Its parent FineWeb is 15T tokens from 96 Common Crawl dumps: text extracted with trafilatura,
English filter (fastText ≥ 0.65), quality and repetition filters, and MinHash deduplication within each dump.
Llama-3-70B-Instruct scored ~460k pages from 0 to 5 for educational value. A regressor on Snowflake-arctic-embed-m
learned those scores (F1 82% at threshold 3) and was run over all of FineWeb. Keeping scores ≥ 3 removed 92% of the
data, leaving 1.3T tokens. Our `sample-10BT` is a random 10B-token subset.

**ClimbMix** (CLIMB, arXiv:2504.13161):

1. Start from Nemotron-CC + SmolLM-Corpus.
2. Embed every document (stella_en_400M_v5) and k-means them into 1,000 clusters (FAISS).
3. Score documents with fastText classifiers for quality, educational value, informational value and advertising
   (trained on 1M Nemotron-340B annotations). Drop clusters scoring below 3.0, leaving 240; merge nearby clusters into
   ~20 topic clusters. That pool is ClimbLab (1.2T tokens).
4. Search the cluster weights: train 350M proxy models on 112 candidate mixtures over three rounds (64, 32, 16), fit a
   LightGBM model that predicts benchmark score from the weights, and keep the best. The objective was PIQA, ARC-Easy
   and HellaSwag validation performance.
5. Sample 400B tokens with those weights. That is ClimbMix.

### What the evidence shows

- **nanochat (same code, only the data changed):** time to GPT-2-level CORE fell from 2h46m to 2h01m (−27%), and a
  d24 model became enough instead of d26. Only ~150 shards (~7B tokens) are needed. ClimbMix was the sixth attempt to
  replace FineWeb-Edu; earlier ones all scored lower on CORE, e.g. vanilla FineWeb (0.2602 → 0.2241), a
  FinePDFs/DCLM/FineWeb-Edu mix (0.2602 → 0.2549) and the Olmo 3 mix (15.5 → 13.8 at d16).
- **CLIMB paper:**
  - The searched mixture beats a random mixture of the same clusters: 1B model, 40B tokens of continued pretraining,
    average 60.41 vs 57.93 (HellaSwag 66.01 vs 62.90).
  - A 950M model trained on 400B ClimbMix tokens averages 53.54 over 12 benchmarks vs Llama-3.2-1B's 51.56. That
    compares released models with different training recipes, not datasets.
  - The paper text gives no numeric, matched comparison against FineWeb-Edu (only a figure).
  - The evals are single runs without error bars.
- **FineWeb paper:** FineWeb-Edu beats FineWeb on MMLU (33% → 37%) and ARC (46% → 57%) at 1.71B parameters and 350B
  tokens. Raising the threshold above 3 "significantly degrades performance on HellaSwag and PIQA", and the classifier
  favors education and history while down-sampling business, entertainment and travel. So FineWeb-Edu is weakest
  exactly on the everyday-commonsense benchmarks that ClimbMix was tuned for.

### What one shard of each looks like (measured)

One shard of nanochat's ClimbMix copy (`shard_00000.parquet`) vs one of our shards (`edufineweb_train_000001.npy`),
both measured in GPT-2 tokens:

| | FineWeb-Edu | ClimbMix |
|---|---|---|
| Characters per GPT-2 token | 4.60 | 4.62 |
| Documents / tokens per shard | 97,866 / 100M | 86,016 / 54.7M |
| Mean / median document length | 1,021 / 620 | 636 / 535 |
| 90th / 99th percentile | 1,921 / 7,784 | 968 / 4,037 |
| Documents > 1,024 tokens (their share of all tokens) | 27% (65%) | 9% (35%) |
| Documents ending with "Question: … Answer: …" | ~1% | ~53% |
| Documents with code | 1.1% | 0.5% |

In random samples, FineWeb-Edu reads like reference and educational pages (biographies, history, guides, science
news). ClimbMix is more everyday (storing peaches, keeping hens, dog allergies, jewelry listings, local news), closer to
the everyday-activity scenarios in HellaSwag and PIQA.

The appended Q&A looks like this, at the very end of an otherwise normal document:

```
...Foreign countries offer Brazil considerable subsidies for this purpose. Norway pledged Brazil $1 billion grant over 7 years.

Question: Which country has pledged Brazil $1 billion grant over 7 years to help combat deforestation? Answer: Norway
```

In 97% of matching documents the first question sits in the last 40% of the text. Neither the dataset cards nor the
parts of the CLIMB paper I read describe where these come from.

### What it means for us

1. **License.** CC BY-NC 4.0, research and development only. Fine for this learning repo, not for a model with
   commercial use. nanochat's copy is labeled MIT on Hugging Face, but repackaging doesn't change the upstream terms.
2. **HellaSwag stops being a clean signal.** The mixture was selected on HellaSwag validation scores, and our
   `hellaswag.py` evaluates the HellaSwag val split. Only ~20 weights were tuned, so the effect is mild, but part of any
   HellaSwag gain would be by construction. Before judging a switch, add evals outside the search set (point 20) and
   compare bits per byte on a shared held-out set (point 21). Validation loss is not comparable across datasets.
3. **No more epochs.** 400B tokens is far more than our ~49B-token budget. Today we repeat 9.9B tokens 5 times;
   Muennighoff et al. (2023) found up to ~4 epochs nearly as good as fresh data, so we're at the edge where repetition
   starts to cost.
4. **Output format.** Half the documents end with a Q&A pair. Expect samples to imitate it, and QA-style benchmarks to
   benefit.
5. **Shorter documents.** Less long-range context to learn, but far less cropping if we adopt BOS-aligned packing
   (point 10).

### How we'd switch

Easiest is nanochat's copy, `karpathy/climbmix-400b-shuffle`:

- 6,543 text parquet shards, each ~250M characters, ~92 MB, ~55M GPT-2 tokens.
- Globally shuffled (seed 42), so the first N shards are a random sample.

Tokenize with GPT-2 into our existing `.npy` format (EOT before every document) by adapting
[fineweb.py](../04_gpt2/fineweb.py) to read these parquet files. The training script only needs a new `data_root`.

| Goal | Shards | Download | Tokenized `.npy` |
|---|---|---|---|
| Same size as today (10B tokens) | ~183 | ~17 GB | ~20 GB |
| Our whole 5-epoch budget as unique data (~49B tokens) | ~900 | ~83 GB | ~99 GB |

The shared `/mnt/storage2` volume had 16 TB free (94% used) when checked.

NVIDIA's original release is already GPT-2 tokenized, which would skip decoding and re-encoding, but it is 2.04 TB and
I haven't checked how its files are ordered.

### Sources

- nanochat: [dev/LOG.md](../resources/nanochat/dev/LOG.md) (2026-03-04, 2026-02-17, 2026-01-15),
  [dev/LEADERBOARD.md](../resources/nanochat/dev/LEADERBOARD.md) (Run 4),
  [dev/repackage_data_reference.py](../resources/nanochat/dev/repackage_data_reference.py)
- Dataset cards: [nvidia/Nemotron-ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix),
  [nvidia/Nemotron-ClimbLab](https://huggingface.co/datasets/nvidia/Nemotron-ClimbLab),
  [karpathy/climbmix-400b-shuffle](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle),
  [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- Papers: [CLIMB, arXiv:2504.13161](https://arxiv.org/abs/2504.13161),
  [FineWeb, arXiv:2406.17557](https://arxiv.org/abs/2406.17557)

---

## Deep dive 2: Muon vs AdamW

**Bottom line.** Muon is the best-supported optimizer upgrade there is, but against a well-tuned AdamW the published
gain is ~1.1–1.3× at our model size. It also shrinks in long, heavily overtrained runs, which is exactly our regime.
PyTorch 2.11 (our env) ships `torch.optim.Muon`, so it's cheap to try. Worth an experiment, not a blind swap.

### What Muon does

For each 2D weight matrix:

1. Keep a momentum buffer of the gradient (Nesterov, μ = 0.95).
2. Orthogonalize it: replace M = USVᵀ by roughly UVᵀ, i.e. set all singular values to ~1. Five Newton–Schulz
   iterations in bf16 do this without an SVD.
3. Step the weight with that matrix, plus decoupled weight decay.

Adam scales each element separately. Muon makes every direction of the matrix update move by the same amount, so
rare directions aren't drowned out by a few dominant ones. Per Keller Jordan:

- **Scope:** only for hidden-layer matrices. "AdamW should be used for the embedding and final classifier head
  layers", and also for biases and norm parameters.
- **Fused QKV:** Muon "works better … if it is applied to their Q, K, V parameters separately, rather than together".
- **Cost:** at most T·m/B extra FLOPs, ~0.7% for our shapes at a 0.5M-token batch. Memory goes down: Muon keeps one
  buffer per matrix instead of Adam's two.

### What it would cover in our model

| Group | Tensors | Params | Optimizer |
|---|---|---|---|
| Block matrices: `c_attn` 2304×768, attn `c_proj` 768×768, `c_fc` 3072×768, MLP `c_proj` 768×3072 | 48 | 84.9M (68.2%) | Muon |
| Token embedding, tied with `lm_head` (50304×768) | 1 | 38.6M (31.0%) | AdamW |
| Position embedding (1024×768) | 1 | 0.8M (0.6%) | AdamW |
| Biases + LayerNorm parameters | 98 | 0.1M (0.1%) | AdamW |

Two things specific to our model:

- **Fused `c_attn`.** Split it into separate q, k, v layers (as nanochat does; point 6 needs this anyway for RoPE and
  QK-norm), or orthogonalize it as a (3, 768, 768) stack.
- **Tied embeddings.** The shared `wte`/`lm_head` stays on AdamW with one learning rate. nanochat uses 0.3 for the
  embedding and 0.008 for `lm_head`, 37× apart, which only works after untying (point 6).

### What nanochat adds on top of plain Muon

From [optim.py](../resources/nanochat/nanochat/optim.py), [gpt.py:419-457](../resources/nanochat/nanochat/gpt.py#L419-L457)
and [base_train.py:371-386](../resources/nanochat/scripts/base_train.py#L371-L386):

| Feature | What it does | nanochat's measured effect |
|---|---|---|
| Polar Express | Better Newton–Schulz coefficients, one set per iteration | *"in the noise"* |
| NorMuon variance reduction | Per-row/column adaptive step size after orthogonalization | *"very small improvement"* |
| MuonEq, Muon+ | Conditioning tweaks before and after orthogonalization | *"(very) slight and optional"* |
| Cautious weight decay | Decay a weight only where the update has the same sign | *"solid improvements"* |
| Weight-decay schedule | Cosine-decayed to 0 over the run | *better than a constant* |
| Momentum schedule | 0.85 → 0.97 over 400 steps, → 0.90 during the final LR decay | not reported separately |
| Weight-decay scaling | λ = 0.28 · √(B/2¹⁹) · (D_ref/D), i.e. ∝ 1/training tokens | — |
| Shape LR multiplier | lr · √max(1, rows/cols) | *flipping it tested worse* |
| Sharded, fused, compiled step | Speed and memory | systems (point 15) |

nanochat's learning rates: Muon 0.02. AdamW: `lm_head` 0.008 (β 0.8/0.96, wd 0.01), embedding 0.3 (β 0.8/0.995,
wd 0.001), eps 1e-10.

Negative results: Hyperball/MuonH, stepping AdamW every other step, and the flipped shape multiplier were all worse.
A ~320-run sweep found that values tuned at d12 *hurt* at d20, and the gains were only 0.0007–0.002 bpb:
hyperparameters are scale-dependent.

The weight-decay scaling hints at something for us: our run is ~37× longer than nanochat's d12 reference
(~49B vs ~1.3B tokens), so by that rule it would want ~37× less weight decay.

### How much faster is Muon?

| Source | Setup | Reported gain |
|---|---|---|
| Keller Jordan blog (2024) | NanoGPT speedrun: 124M, FineWeb, to 3.28 val loss | 1.35× |
| Keller Jordan blog | 1.5B model to GPT-2 XL HellaSwag level, both optimizers tuned | 10 vs 13.3 8×H100-hours (1.33×) |
| Moonlight (Moonshot AI, 2025) | 399M–1.5B, compute-optimal scaling laws | ~2× (Muon needs 52% of AdamW's FLOPs) |
| Wen et al. (Stanford, 2025) | 130M–1.2B, 1–16× Chinchilla, every optimizer carefully tuned | ~1.3× at 0.1B, ~1.1× at 1.2B |

More from Wen et al.:

- Muon is best at 1–4× Chinchilla. At 8× or more, Soap and Kron overtake it; at 16× with 130M parameters, even
  NAdamW beats it.
- Most 2× claims come from weak AdamW baselines. Tuning only AdamW's learning rate in the GPT-3 recipe at 100M
  already gives up to ~2×.
- Comparing intermediate checkpoints misleads, because rankings flip during the final LR decay.

**Where we sit.**

- Chinchilla is ~20 tokens per non-embedding parameter, ~1.7B tokens for our ~85M. Our ~49B-token run is
  ~29× Chinchilla: beyond what Wen et al. tested, and on the side where Muon's lead was smallest.
- nanochat trains at ~0.5× Chinchilla, where Muon looks best.
- Our AdamW learning rate (6e-4) is the stock GPT-3 value and was never tuned for this setup. A learning-rate sweep
  could be worth as much as switching optimizers.

### How we'd implement it

**Option A: PyTorch's built-in `torch.optim.Muon` (recommended first step).**

- Uses Keller's Newton–Schulz coefficients, Nesterov momentum 0.95, wd 0.1. 2D parameters only.
- `adjust_lr_fn`: `"original"` scales the step by √max(1, rows/cols) (Keller's version, lr ~0.02).
  `"match_rms_adamw"` scales it by 0.2·√max(rows, cols) so the update size matches AdamW's; per Moonlight we can
  then reuse lr 6e-4, wd 0.1 and our LR schedule unchanged.
- Works with DDP as is: DDP averages the gradients, then every rank runs the same Muon step. Each GPU orthogonalizes
  all 48 matrices, so the overhead is ~W × 0.7%, about 6% on 8 GPUs. nanochat avoids this by splitting the matrices
  across GPUs (point 15).
- Changes to `train_tiny_llama.py`:
  1. Two optimizers: Muon for the block matrices, AdamW for everything else; step and zero both.
  2. The schedule becomes a multiplier: `group["lr"] = group["initial_lr"] * lr_mult`.
  3. Split `c_attn` into q, k, v.
  4. Save both optimizers' state in checkpoints.
- Gradient clipping can stay as it is. Muon's step size doesn't depend on gradient scale, so clipping only affects
  AdamW and the momentum mix.

**Option B: port nanochat's `MuonAdamW`.** Brings cautious weight decay, NorMuon and the other extras, plus sharded
distributed steps. But it syncs gradients itself, so it replaces DDP (point 15), and clipping must move after the
sync or go (point 17). Do this only once Option A shows a win.

### Proposed experiment

The evidence is weakest in our regime, so measure it rather than assume it:

1. **AdamW baseline sweep:** lr 6e-4 (current), 1.2e-3, 1.8e-3.
2. **Muon (Option A):** `match_rms_adamw` at lr 6e-4, and `original` at lr 0.02.
3. **Two run lengths, each with its own full LR schedule:** ~1.7B tokens (1× Chinchilla, ~3,200 steps) and ~7B tokens
   (4×, ~13,000 steps). Compare final val loss and HellaSwag. If Muon's lead holds or grows from the short run to the
   long one, try it on the full ~49B-token run.

Everything else (data order, warmup, batch, seeds) stays identical across runs.

### Sources

- nanochat: [optim.py](../resources/nanochat/nanochat/optim.py), [dev/LOG.md](../resources/nanochat/dev/LOG.md)
  (2026-01-10 Muon upgrades, 2026-01-19 to 22 sweep, 2026-01-29 MuonH, 2026-02-03 entries)
- [Keller Jordan, "Muon: An optimizer for hidden layers in neural networks"](https://kellerjordan.github.io/posts/muon/)
- [Liu et al., "Muon is Scalable for LLM Training" (Moonlight), arXiv:2502.16982](https://arxiv.org/abs/2502.16982)
- [Wen et al., "Fantastic Pretraining Optimizers and Where to Find Them", arXiv:2509.02046](https://arxiv.org/abs/2509.02046)
- PyTorch `torch.optim.Muon` (torch 2.11, `torch/optim/_muon.py`)

---

## Deep dive 3: Value embeddings

**Bottom line.** Value embeddings add a lot of capacity at almost no compute cost, and every source that tried them
reports a gain. For our model the price is mostly in parameters, not FLOPs: 124M → 356M parameters, ~2.9× the
gradient traffic per step, and several GB more memory per GPU. A no-new-parameters variant (ResFormer's value
residual) exists if that price is too high. All costs below are estimates from the shapes; nothing was measured.

### What it is

A value embedding is an extra token-embedding table whose row for the current token is added to a layer's attention
values:

```
v = W_v · x + gate · VE[token]
```

Each attention layer gets direct access to "which token is at this position" in its value path, however much the
residual stream has transformed it by then. The cost is one table lookup and one add.

### Where it comes from

- **ResFormer** (Zhou et al., arXiv:2410.17897): the "value residual". Layer n mixes the *first* layer's values into
  its own: V_n = λ₁·V₁ + λ₂·H_{n−1}W^V_n. No new parameters beyond the λs.
  - Reported "equivalent validation loss with 16.11% fewer model parameters and 20.3% less training data".
  - Tested at 82M–468M parameters on 20B tokens, and at 1.6B on ~200B tokens. At 468M the downstream average went
    40.6 → 42.3.
  - Only skip connections from V₁ helped; using later layers' values as the source did not.
- **modded-nanogpt** turned this into separate learned tables (*value embeddings*, record of 12/04/24: 4.66 → 4.41
  min, −5%). Later records shared them in a U-shape, split and sparsified them, added gates, untied and regrouped
  them. Most of those records bundle several changes, so only the first gives a clean number.
- **nanochat** (Jan 2026) tried tables on every layer, every other layer, U-shaped, front-only and back-only.
  - Every other layer won, and the gate helped.
  - Every attempt to save parameters failed: sharing tables, low-rank tables, projections.
  - *"The models love Value Embeddings… wins across all x axes of steps, flops and wall clock."*
  - No VE-only bpb number is in the log.
  - The gate's current form came from the autoresearch round in the Run 5 record (2.02h → 1.80h, together with ~15
    other changes).

### nanochat's exact design

From [gpt.py](../resources/nanochat/nanochat/gpt.py):

| Aspect | nanochat |
|---|---|
| Which layers | `i % 2 == (n_layer − 1) % 2`: every other layer, last layer always included (6 of 12) |
| Table shape | `vocab × (n_kv_head · head_dim)`, the same width as `v` |
| Mixing | `v = v + gate · ve`, with `gate = 3 · sigmoid(W_g · x[..., :12])`, one gate per head, in (0, 3) |
| Gate input | Only the first 12 channels of the block's normalized input; `W_g` is 12 → n_heads, no bias |
| Init | Table uniform with std 1/√d (like `c_v`); `W_g` uniform(0, 0.02), so the gate starts at ~1.5 |
| Optimizer | AdamW, lr 0.15 (half the embedding lr), β (0.8, 0.995), wd 0.01, stored in bf16; `W_g` goes to Muon |

Before autoresearch the gate was 2·sigmoid over 32 channels, zero-initialized (gate 1.0), and the tables had no weight
decay.

### What it would mean for our model

| | Today | With 6 value-embedding tables |
|---|---|---|
| Parameters | 124.5M | 356.3M (+231.8M: 6 × 50,304 × 768) |
| FLOPs per token | — | +<0.1% (lookup, add, a 12×12 gate) |
| Extra memory per GPU (fp32 weights + grads + AdamW moments + DDP buckets) | — | ~4.5 GB (estimate) |
| Gradient all-reduce per step (fp32) | 0.5 GB | 1.4 GB |
| Checkpoint with optimizer state | ~1.5 GB | ~4.3 GB (×5 epochs ≈ 21 GB) |

Things to know:

- **Our tables are bigger than nanochat's.** Our 50K vocabulary makes each table 1.5× larger than with nanochat's 32K.
  A smaller tokenizer (point 11) would shrink them.
- **Memory.** ~4.5 GB more per GPU may not fit at micro-batch 32 on a 40 GB A100. The fallback is micro-batch 16 with
  2× gradient accumulation, which keeps the total batch the same.
- **Communication.** DDP all-reduces dense gradients for every table every step, and this node's A100s are PCIe-only
  (no NVLink). Part of it overlaps with backward. Mitigations: DDP's bf16 gradient compression hook (halves the
  traffic), or a sharded optimizer (point 15).
- **Weight decay.** Our `configure_optimizers` would put the tables in the decayed group (wd 0.1). Decoupled decay hits
  every row every step, so rows of rare tokens shrink between appearances. nanochat uses wd 0.01; give the tables
  their own group.
- **Learning rate.** nanochat's 0.15 sits in a different regime (normalized embeddings, different init, everything
  tuned jointly) and doesn't transfer. The tables need their own learning rate, chosen by a small sweep.
- **Our regime (hypothesis, not evidence).** We train ~29× Chinchilla, i.e. far more data than a 124M model can
  absorb. Extra capacity at no compute cost is plausibly worth *more* here than in nanochat's ~0.5× regime, the
  opposite of Muon.

### Implementation sketch

About 30 lines in `train_tiny_llama.py`. `c_attn` doesn't need splitting, because we already split q, k, v after it.

```python
def has_ve(layer_idx, n_layer):  # every other layer, last layer always included
    return layer_idx % 2 == (n_layer - 1) % 2

# CausalSelfAttention.__init__: self.ve_gate = nn.Linear(12, config.n_head, bias=False) if use_ve else None
# CausalSelfAttention.forward(self, x, ve=None), after splitting q, k, v into (B, T, n_head, head_size):
if ve is not None:
    gate = 3 * torch.sigmoid(self.ve_gate(x[..., :12]))           # (B, T, n_head), in (0, 3)
    v = v + gate.unsqueeze(-1) * ve.view(B, T, self.n_head, hs)

# GPT.__init__: self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(vocab_size, n_embd)
#                                                  for i in range(n_layer) if has_ve(i, n_layer)})
# GPT.forward: ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None; x = block(x, ve)
```

Also needed: `Block.forward` passes `ve` through to attention; `configure_optimizers` gets a separate group for the
tables (own lr, wd 0.01); init as in nanochat. Generation is unaffected (no KV cache).

### Adoption (checked November 2026)

Neither technique is used by any major open-weight transformer LLM I could find (searched for value residuals and
value embeddings in recent open-model architectures). Where they do appear:

| Where | What | Status |
|---|---|---|
| RWKV-7 "Goose" (2025) | Option B: first layer's value mixed into every later layer through a learned, data-dependent gate (lerp). "We adapted the idea of Value Residual Learning [Zhou et al. (2024)]… shown to improve the final language modeling loss." | Released, Apache 2.0: 0.19B–2.9B (World v3), 0.17B–1.47B (Pile). An RNN / linear-attention model, not a transformer |
| modded-nanogpt, nanochat | Value residual (Nov 2024), then value-embedding tables | Speedrun / educational code |
| "Bank of Values" (arXiv:2606.02780, 2026; code is a nanochat fork) | Per-token value tables in the last third of layers | Research, 135M and 780M: improves val loss; adding the context-dependent value back "provides little additional benefit" |
| ARLoop (arXiv:2611.05234, 2026) | Looped transformer; appendix ablates value residuals | Research models 0.6B and 1.2B released; exact use in them unverified |
| Gemma 3n (Google, 2025) | Related, not the same: "per-layer embeddings", a token-indexed signal fed to every layer, stored outside accelerator memory | Production on-device model; docs don't say how it is combined with each layer |

Why not mainstream yet (my reading, not a sourced fact): the largest published tests are ~1–3B parameters, and labs
tend to adopt architecture changes only after someone proves them at scale. For value-embedding tables there is also
a size issue: with a 150K vocabulary and 8K width, each table is ~1.2B parameters, which is why Gemma 3n keeps its
per-layer embeddings off the accelerator.

For a 124M learning project this isn't a reason to avoid B. It's cheap, and RWKV-7 shows it surviving into released
models up to ~3B. The Bank of Values result adds a fourth placement for option A: tables only in the last third of
the layers (4 of 12, +155M parameters).

### Options

| Option | What | Extra params | Expected effect |
|---|---|---|---|
| A | nanochat-style: 6 gated tables on alternating layers | +232M | Largest gain per nanochat; full memory and communication cost |
| B | ResFormer value residual: `v_n += λ_n · v_1`, learned λ per layer, no tables | +12 scalars | Smaller gain; essentially free |
| C | Fewer tables, e.g. 3 (first, middle, last layer) | +116M | Between A and B; nanochat found fewer tables worse than alternating |
| D | Tables only in the last third of the layers (Bank of Values placement) | +155M | Research result at 135M and 780M; not compared against nanochat's alternating layout |

### Option B in detail: the value residual

**Mechanism** (ResFormer, Eq. 5). The first attention layer computes its values V₁ as usual. Every later layer n
mixes V₁ into its own values before attention:

```
V_n = λ_{n,1} · V₁ + λ_{n,2} · (H_{n−1} W^V_n)        then   U_n = A_n · V_n
```

The attention pattern A_n is unchanged (same q, k); only the content being averaged changes. Gradients from every
layer flow back into layer 1's value projection.

**Why it helps (the paper's framing).** In deep layers attention tends to *concentrate*: many heads put most of their
weight on a few tokens, and hidden states at different positions become similar. Whatever a head attends to then
carries little token-specific information. V₁ is still close to "which token is here" (layer 1's input is only the
embeddings), so mixing it in gives each deep layer clean per-token content to move around.

**Relation to option A.** Layer 1's input depends only on token and position, so V₁ is effectively a value
embedding: *one* table, shared by all layers, forced to be a projection of the token (and position) embedding. Option A
gives each layer its own free table. B sits at the "shared, projected" end that nanochat found weaker than full tables,
but it costs nothing.

**What the paper measured.**

| Variant | λ | 82M, 8-layer val loss |
|---|---|---|
| Vanilla transformer | — | 2.739 |
| Hidden residual (mix in H₀ instead of V₁) | 0.5 / 0.5 | 2.781 (worse) |
| Identity-ResFormer | fixed 0.5 / 0.5 | 2.712 |
| Learnable-ResFormer | learned, init 0.5 | 2.705 |
| Constant-ResFormer | 2·V₁ + V_n | 2.700 |
| Sparse-ResFormer | 5·V₁ + V_n, only layers 6–8 | 2.687 |
| Learnable-ResFormer Plus | λ_{n,2} init 0.5; λ_{n,1} = softmax over layers × learned scale | 2.681 |

- Headline: "equivalent validation loss with 16.11% fewer model parameters and 20.3% less training data".
- 468M on 20B tokens: downstream average 40.6 → 42.3 (Learnable).
- The source must be layer 1's *values*. Mixing in the raw embedding stream (H₀) made it worse, and V₂ as the source
  gave "no significant benefit".
- Caveats: mostly single runs; largest test 1.6B on ~200B tokens; the paper says learnable λ "still falls short of
  identifying the optimal" values.

**In our model.**

```python
# GPT.__init__: two 1-D parameters, so configure_optimizers puts them in the no-weight-decay group
self.v1_lambdas = nn.Parameter(torch.full((config.n_layer,), 0.5))   # weight on layer 1's values
self.v_lambdas  = nn.Parameter(torch.full((config.n_layer,), 0.5))   # weight on the layer's own values

# CausalSelfAttention.forward(self, x, v1, lam1, lam): after q, k, v = self.c_attn(x).split(...)
if v1 is None:
    v1 = v                        # first layer: its values become v1 for all later layers
else:
    v = lam1 * v1 + lam * v       # value residual
# ... attention as before; return self.c_proj(y), v1

# Block.forward passes v1 through and returns it; GPT.forward:
v1 = None
for i, block in enumerate(self.transformer.h):
    x, v1 = block(x, v1, self.v1_lambdas[i], self.v_lambdas[i])
```

- **Pitfall:** a single `(n_layer, 2)` λ tensor is 2-D, so our `configure_optimizers` would weight-decay it toward 0,
  shrinking every layer's values. Keep the λs 1-D.
- **Cost:** 24 scalars, one multiply-add per value element per layer, one extra (B, T, 768) activation kept for
  backward. No change to memory, communication or checkpoints worth mentioning.
- **Learning rate:** the λs train with our lr 6e-4. Scalars may want a higher one (nanochat uses 0.5 for its additive
  x0 scalars, 0.005 for multiplicative ones); a knob to keep in mind.
- **Position:** our V₁ includes the learned position embedding, so position also leaks into every layer's values. With
  RoPE (point 6) V₁ would carry token identity only.
- **Related points:** point 4's x0 scalars are a similar "skip from the input" idea, applied to the residual stream;
  if both are adopted, test them separately. nanochat never tried B (its log has no value-residual entry); its
  "skip connection" experiment was a hidden-state skip, which also came out slightly worse.

### Possible tests (for you to decide)

- Baseline vs A vs B at a short budget (~1.7B tokens, full LR schedule each): final val loss, HellaSwag, tokens/s,
  peak memory.
- For A: a small learning-rate sweep for the tables only, and wd 0.01 vs 0.1.
- Measure memory and step time first; if A doesn't fit at micro-batch 32, rerun with 16 × 2 accumulation.

### Sources

- nanochat: [gpt.py](../resources/nanochat/nanochat/gpt.py), [dev/LOG.md](../resources/nanochat/dev/LOG.md)
  (2026-01-16, 2026-01-17, 2026-01-27), commits `0b58d70`, `9a88194`, `e85db6b` (alternating design), `6ed7d1d`
  (autoresearch gate changes)
- [Zhou et al., "Value Residual Learning For Alleviating Attention Concentration In Transformers", arXiv:2410.17897](https://arxiv.org/abs/2410.17897)
- [modded-nanogpt README, record history](https://github.com/KellerJordan/modded-nanogpt)

---

## Deep dive 4: Per-layer residual scalars

**Bottom line.** Two learned scalars per layer: one rescales the residual stream, one re-injects the input embedding.
Cost is 24 parameters and essentially no compute or memory. nanochat measured a consistent gain at every depth, and
its d12 model has our width and depth. This is the cheapest well-evidenced change on the list. The main design
choices are how to scale `x0` and what learning rate the scalars get.

### What it does

Before every block i:

```
x = resid_λ[i] · x  +  x0_λ[i] · x0        # x0 = the input embedding, computed once
x = block_i(x)
```

- **x0_λ (additive):** feeds the raw token embedding back into the residual stream at every layer. Each layer gets
  direct access to "which token is here", and the embeddings get a short gradient path from every layer.
- **resid_λ (multiplicative):** rescales the residual stream before each block. Our blocks are pre-LN
  (`x + f(LN(x))`) and the model ends with `ln_f`, so the overall scale of `x` doesn't matter; what changes is the
  *relative* weight of everything accumulated so far vs. this block's new contribution and the re-injected `x0`.

### Evidence

- **nanochat** (commit `aa530cd`, 2026-01-11, "solid bump to val_bpb"), x0_λ starting at 0 and resid_λ at 1:

  | Depth | Baseline val bpb | With scalars | Δ |
  |---|---|---|---|
  | d8 | 1.0885 | 1.0782 | −0.0103 |
  | d12 (our width and depth) | 0.9770 | 0.9693 | −0.0077 |
  | d16 | 0.9059 | 0.9002 | −0.0057 |
  | d20 | 0.8565 | 0.8526 | −0.0039 |

  - Most of the gain comes from x0_λ; resid_λ adds "small additional improvement".
  - Learning-rate sensitivity differs a lot: x0_λ tolerates a high LR (~0.5); resid_λ needs ~100× less (~0.005),
    because a multiplier compounds through the layers.
  - Later tuning: x0_λ Adam β1 = 0.96 gave −0.0007 at d20, with a cliff at 0.98.
  - Autoresearch round 2 (`a825e63`, 2026-03-14, part of the Run 6 record) replaced the neutral start with
    depth-dependent values: resid_λ 1.15 → 1.05 and x0_λ 0.20 → 0.05 from first to last layer.
- **In our loss units (estimate):** −0.0077 bpb at ~4.7 bytes per GPT-2 token is about −0.025 nats of val loss,
  if the gain transferred as is. nanochat measured it with Muon and its own architecture.
- **modded-nanogpt:** the same `x = x_λ·x + x0_λ·x0` form, part of record 9 (11/06/24, "Value and embedding skip
  connections, momentum warmup, logit softcap", 10.8 → 8.2 min, bundled). An analysis of the trained values found
  them far from uniform: one mid layer flips the sign of x_λ, and ~80% of the last layer's input is the input
  embedding (snimu's blog, below).

### How common is it

- **This exact form** (two scalars per layer): speedrun lineage only (modded-nanogpt, nanochat).
- **The broader family, learned or scaled residual connections:** ReZero and LayerScale (learned branch scales),
  DeepNorm (fixed stream scaling; used by GLM-130B), DenseFormer (learned averaging of all earlier layers' outputs),
  Hyper-Connections (several parallel residual streams with learned mixing).
- **In a frontier model:** DeepSeek's mHC (Manifold-Constrained Hyper-Connections, arXiv:2512.24880, ICML 2026)
  constrains hyper-connection mixing to keep training stable, reports 6.7% time overhead at 4 streams, and per
  Sebastian Raschka's architecture gallery is used in DeepSeek V4-Pro and V4-Flash. Much more elaborate than two
  scalars, but the same idea: let the model learn how layers combine.

### What it would mean for our model

```python
# GPT.__init__: two 1-D parameters, so configure_optimizers puts them in the no-weight-decay group
self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))

# GPT.forward
x = self.transformer.wte(idx) + self.transformer.wpe(pos)
x0 = x
for i, block in enumerate(self.transformer.h):
    x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
    x = block(x)
```

Design choices:

1. **Starting values.** Neutral (1 and 0) means the model starts out identical to today's. nanochat's depth-dependent
   values were tuned together with its whole architecture and won't transfer.
2. **Scale of `x0`.** nanochat's x0 is RMS-normalized (each token vector has RMS 1). Ours would be the raw
   `wte + wpe` sum (std 0.02 at init), while the residual stream grows with depth in a pre-LN GPT-2. In late layers
   x0_λ would have to grow large to matter, which is slow at our lr. Options: normalize x0 once (a parameter-free
   RMS/LayerNorm), or give x0_λ a higher learning rate.
3. **Learning rates.** With our single AdamW they'd train at 6e-4, the same for both. nanochat's numbers (x0 ~0.5,
   resid ~0.005) say they want very different LRs. That needs separate optimizer groups, i.e. the same per-group LR
   mechanism point 2 would add.
4. **Weight decay.** Keep both 1-D, so our `configure_optimizers` doesn't decay them toward 0 (that would push
   resid_λ toward 0 and erase the residual stream).
5. **Tied embeddings.** x0_λ sends more input-side gradient into `wte`, which is also our `lm_head`. Unknown effect;
   worth watching.

Cost: 24 scalars; per layer one multiply-add over the (B, T, 768) stream, which `torch.compile` fuses with
neighbouring ops; one extra activation (x0) kept for backward. Old checkpoints won't load strictly (two new
parameters). Logging the 24 values during training is a cheap, interpretable bonus: it shows which layers want the
embedding back.

### Options

| Option | What | Expected effect |
|---|---|---|
| A | Both scalars, neutral start, own optimizer groups | Full nanochat gain, if it transfers |
| B | x0_λ only | Most of the gain per nanochat; one group, one knob |
| C | Skip | — |

### Possible tests (for you to decide)

- Baseline vs A vs B at ~1.7B tokens, full LR schedule each: final val loss, HellaSwag.
- For the chosen option: raw vs normalized x0, and 2–3 learning rates for the scalars.
- Log the λ values every eval to see what the model learns.

### Sources

- nanochat: [gpt.py](../resources/nanochat/nanochat/gpt.py), [dev/LOG.md](../resources/nanochat/dev/LOG.md)
  (2026-01-11, 2026-01-19 to 22), commits `aa530cd`, `a825e63`
- [modded-nanogpt README](https://github.com/kellerjordan/modded-nanogpt);
  [snimu, "modded-nanogpt lambdas"](https://snimu.github.io/2025/08/11/modded-nanogpt-lambdas.html)
- [Xie et al. (DeepSeek-AI), "mHC: Manifold-Constrained Hyper-Connections", arXiv:2512.24880](https://arxiv.org/abs/2512.24880);
  [Sebastian Raschka, LLM architecture gallery: mHC](https://www.sebastianraschka.com/llm-architecture-gallery/mhc/)
