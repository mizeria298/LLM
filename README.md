# LLMs from scratch

My hands-on learning path through large language models.

## Highlights

- **Pretrained GPT-2 (124M) from scratch** on ~49B tokens of FineWeb-Edu with multi-GPU DDP:
  **31.0% HellaSwag**, vs 29.6% for OpenAI's GPT-2 124M.
- **RLHF with PPO written from scratch** (value head, GAE, clipped losses, adaptive KL penalty) to make a
  summarization model less toxic.
- **LoRA fine-tuning** of FLAN-T5: trains 1.4% of the parameters and matches full fine-tuning
  (ROUGE-1 0.23 → 0.44).
- **Backpropagation by hand** through an MLP with BatchNorm, without autograd.

## Skills

| Area | Topics |
|------|--------|
| Architectures | MLP, BatchNorm / LayerNorm, WaveNet, decoder-only Transformer, multi-head causal self-attention, GPT-2 |
| Tokenization | Byte-level BPE, regex pre-tokenization, tiktoken |
| Pretraining | AdamW, warmup + cosine LR schedule, gradient accumulation and clipping, weight initialization |
| Performance and scale | bf16 mixed precision, TF32, `torch.compile`, FlashAttention (SDPA), DDP with `torchrun`, sharded data loading |
| Fine-tuning and alignment | Instruction fine-tuning, LoRA / PEFT, RLHF with PPO, reward models, KL penalty |
| Evaluation | HellaSwag, ROUGE, toxicity scoring |
| Tools | PyTorch, Hugging Face Transformers / Datasets / PEFT, tiktoken, Poetry |

## Roadmap

| # | Step | Source | Code | Status |
|---|------|--------|------|:------:|
| 1 | [Makemore: from bigram to WaveNet](#1-makemore--01_makemore) | [Karpathy: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | [01_makemore](01_makemore/) | done |
| 2 | [Let's build GPT](#2-lets-build-gpt--02_gpt) | [Karpathy (video)](https://www.youtube.com/watch?v=kCc8FmEb1nY) | [02_gpt](02_gpt/) | done |
| 3 | [Let's build the GPT tokenizer](#3-lets-build-the-gpt-tokenizer--03_tokenizer) | [Karpathy (video)](https://www.youtube.com/watch?v=zduSFxRajkE) | [03_tokenizer](03_tokenizer/) | done |
| 4 | [Deep dive into LLMs like ChatGPT](#4-deep-dive-into-llms-like-chatgpt) | [Karpathy (video)](https://www.youtube.com/watch?v=7xTGNNLPyMI) | watch only | done |
| 5 | [Let's reproduce GPT-2 (124M)](#5-lets-reproduce-gpt-2-124m--04_gpt2) | [Karpathy (video)](https://www.youtube.com/watch?v=l8pRSuU81PU) | [04_gpt2](04_gpt2/) | done |
| 6 | [Generative AI with Large Language Models](#6-generative-ai-with-large-language-models--06_generative-ai-with-llms) | [DeepLearning.AI](https://www.deeplearning.ai/courses/generative-ai-with-llms/) | [06_Generative AI with LLMs](06_Generative%20AI%20with%20Large%20Language%20Models/) | done |
| 7 | Pretraining LLMs | [DeepLearning.AI](https://www.deeplearning.ai/short-courses/pretraining-llms/) | — | todo |
| 8 | LLM Course | [Hugging Face](https://huggingface.co/learn/llm-course) | — | todo |
| 9 | [Llama architecture: RoPE, RMSNorm, SwiGLU, GQA](#9-llama-architecture--05_tiny_llama-in-progress) | [Llama 3](https://arxiv.org/abs/2407.21783) · [RoFormer](https://arxiv.org/abs/2104.09864) · [GQA](https://arxiv.org/abs/2305.13245) | [05_tiny_llama](05_tiny_llama/) | in progress |
| 10 | FSDP training script, FLOP/s measurement | [ZeRO](https://arxiv.org/abs/1910.02054) · [Megatron-LM](https://arxiv.org/abs/1909.08053) | — | todo |
| 11 | Finetuning Large Language Models | [DeepLearning.AI](https://www.deeplearning.ai/short-courses/finetuning-large-language-models/) | — | todo |
| 12 | LoRA from scratch, fine-tune Llama | [LoRA](https://arxiv.org/abs/2106.09685) | — | todo |
| 13 | Reinforcement Learning From Human Feedback | [DeepLearning.AI](https://www.deeplearning.ai/short-courses/reinforcement-learning-from-human-feedback/) | — | todo |
| 14 | DPO and GRPO on Llama | [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) | — | todo |
| 15 | Quantization Fundamentals | [DeepLearning.AI](https://www.deeplearning.ai/short-courses/quantization-fundamentals-with-hugging-face/) | — | todo |
| 16 | Quantization in Depth | [DeepLearning.AI](https://www.deeplearning.ai/short-courses/quantization-in-depth/) | — | todo |
| 17 | fp16 → int8 quantization module, serving Llama with vLLM and llama.cpp | [FlashAttention](https://arxiv.org/abs/2205.14135) · [vLLM](https://github.com/vllm-project/vllm) · [llama.cpp](https://github.com/ggml-org/llama.cpp) | — | todo |
| 18 | ReAct agent loop with external tools and a Python REPL | [Agents Course](https://huggingface.co/learn/agents-course) · [Context Course](https://huggingface.co/context-course) · [ReAct](https://arxiv.org/abs/2210.03629) | — | todo |

## What I learned

### 1. Makemore — [01_makemore](01_makemore/)

- Bigram model, first from counts, then as a one-layer neural net; negative log-likelihood, smoothing, sampling ([01_bigram](01_makemore/01_bigram.ipynb))
- MLP language model with learned character embeddings (Bengio et al., 2003); train/val/test splits, learning-rate search ([02_mlp](01_makemore/02_mlp.ipynb))
- Diagnosing training from activation and gradient statistics; Kaiming init, BatchNorm ([03_mlp2](01_makemore/03_mlp2.ipynb))
- Backpropagation by hand through cross-entropy, BatchNorm, tanh and embeddings, checked against autograd ([04_backprop](01_makemore/04_backprop.ipynb))
- WaveNet-style hierarchical model built from my own PyTorch-like layers; val loss 2.105 → 1.993 ([05_wavenet](01_makemore/05_wavenet.ipynb))

### 2. Let's build GPT — [02_gpt](02_gpt/)

- Self-attention derived step by step: masked averaging as a matrix multiply, then softmax weights, then queries, keys and values ([gpt_dev.ipynb](02_gpt/gpt_dev.ipynb))
- Decoder-only Transformer: multi-head causal attention, feed-forward layers, residual connections, pre-LayerNorm, dropout
- Why attention is scaled by 1/√d_k: unscaled scores push softmax towards one-hot
- Trained a 6-layer, ~10M-parameter character-level GPT on Tiny Shakespeare ([v2.py](02_gpt/v2.py))

### 3. Let's build the GPT tokenizer — [03_tokenizer](03_tokenizer/01_tokenizer.ipynb)

- Unicode code points vs UTF-8 bytes
- Byte-level BPE from scratch: training merges, encoding, decoding, compression ratio
- GPT-2's regex pre-tokenization, which stops merges from crossing word, number and punctuation boundaries
- tiktoken: how the GPT-2 and GPT-4 (`cl100k_base`) tokenizers differ, e.g. on whitespace

### 4. Deep dive into LLMs like ChatGPT

- The full pipeline: web data (FineWeb) → tokenization → pretraining a base model → supervised fine-tuning into an assistant
- Reinforcement learning and reasoning models (DeepSeek-R1); RLHF and its limits (reward hacking)
- Model behavior: hallucinations, tool use (search, code), knowledge in the weights vs in the context window

### 5. Let's reproduce GPT-2 (124M) — [04_gpt2](04_gpt2/)

- GPT-2 implemented from scratch and checked by loading OpenAI's weights from Hugging Face ([train_gpt2.py](04_gpt2/train_gpt2.py))
- Faster training: bf16 autocast, TF32, `torch.compile`, FlashAttention via `scaled_dot_product_attention`, vocabulary padded to 50304, fused AdamW
- GPT-3 training recipe: AdamW (β₂ = 0.95, weight decay 0.1), warmup + cosine LR, gradient clipping, 0.5M-token batches through gradient accumulation
- Multi-GPU training with DDP (`torchrun`) on an A100 cluster; sharded FineWeb-Edu pipeline ([fineweb.py](04_gpt2/fineweb.py)), extended to reshuffle shards and documents every epoch
- **Result:** 5 epochs (~49B tokens), val loss 3.08, **HellaSwag 31.0%** vs 29.6% for OpenAI's GPT-2 124M ([hellaswag.py](04_gpt2/hellaswag.py), curves in [plot_log.ipynb](04_gpt2/plot_log.ipynb))

### 6. Generative AI with Large Language Models — [06_Generative AI with LLMs](06_Generative%20AI%20with%20Large%20Language%20Models/)

- Prompt engineering for dialogue summarization with FLAN-T5: zero-, one- and few-shot prompts, generation settings such as sampling and temperature ([week1](06_Generative%20AI%20with%20Large%20Language%20Models/week1.ipynb))
- Full instruction fine-tuning with the Hugging Face `Trainer`, scored with ROUGE: ROUGE-1 0.23 → 0.44 on DialogSum ([week2](06_Generative%20AI%20with%20Large%20Language%20Models/week2.ipynb))
- LoRA (PEFT) on the attention q/v projections: 1.4% of the parameters trained, same ROUGE as full fine-tuning
- RLHF: PPO written from scratch instead of using `trl` (value head, GAE, clipped policy and value losses, adaptive KL penalty against a frozen reference model), with a RoBERTa hate-speech classifier as the reward model; mean toxicity 0.022 → 0.015 ([week3](06_Generative%20AI%20with%20Large%20Language%20Models/week3.ipynb))
- Theory: scaling laws and compute-optimal (Chinchilla) training, Constitutional AI, distillation / quantization / pruning for deployment, RAG and ReAct

### 9. Llama architecture — [05_tiny_llama](05_tiny_llama/) (in progress)

- Refactored the GPT-2 trainer into a configurable script with per-epoch checkpoints, as the base for a Llama-style model ([train_tiny_llama.py](05_tiny_llama/train_tiny_llama.py))
- Reviewed what Karpathy's nanochat adds on top of this baseline (Muon optimizer, value embeddings, residual scalars, data mix, sliding-window attention) and weighed each change ([nanochat_improvements.md](05_tiny_llama/nanochat_improvements.md))

## Setup

Two independent Poetry environments, one per machine:

| env | where | Python | PyTorch |
|-----|-------|--------|---------|
| `envs/legacy`  | old PC (GTX 970) | 3.10 | 2.7.1 + cu118 |
| `envs/cluster` | cluster (A100)   | 3.12 | >=2.9 + cu128 |

```bash
poetry -P envs/cluster install --no-root   # or envs/legacy
source envs/cluster/.venv/bin/activate     # Windows: envs\legacy\.venv\Scripts\activate
```
