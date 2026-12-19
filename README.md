<div align="center">

# HintWeave

**Conversational retrieval for the vector index you already have.**

HintWeave turns a whole conversation into one query vector, so follow-up questions like "how do I clear it?" find the right passage in your existing all-MiniLM-L6-v2 index. v0.4.0 adds a reranker cascade that reads the conversation beside each candidate. No re-indexing, no rewriting model, no LLM.

| **83.8% Recall@10** | **49.3% Hits@1** | **0.26 s** | **63M params** |
|:---:|:---:|:---:|:---:|
| on full TopiOCQA, 25.7M passages; ConvSearch-R1 with a 3B LLM: 72.0 | right passage ranked first, up from 25.3% | per search on a laptop GPU; ~10 ms for the encoder alone | in all, and no LLM in the loop |

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-rohan21s%2Fhintweave-yellow?style=flat-square)](https://huggingface.co/rohan21s/hintweave)
[![Release v0.4.0](https://img.shields.io/badge/release-v0.4.0%20(V27%20%2B%20R12)-green?style=flat-square)](https://github.com/ron2111/hintweave/releases/tag/v0.4.0)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-library%20%2B%20CLI-orange?style=flat-square&logo=rust)](Cargo.toml)

[Try the live demo](https://huggingface.co/spaces/rohan21s/hintweave) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Quick start](#quick-start) · [Model details](#model-details) · [Model card](https://huggingface.co/rohan21s/hintweave)

</div>

## Same question, different result

> **Earlier turn** "The printer has a paper jam."
> **Question** "How do I clear it?"

| Input to HintWeave | First passage retrieved | Cosine |
|---|---|---:|
| "How do I clear it?" | Clear stored browser data | 0.404 |
| Earlier turn + question | Open the rear access door and remove the trapped sheet | **0.654** |

The question alone has no subject, so it matches the wrong "clear". With the earlier turn, the same encoder lands on the printer passage. Measured with the v0.3.0 int8 model and the [demo's](space/app.py) five original help passages.

## How it works

Encode the chat history and the new question in one pass, then average only the question's tokens. The history shapes the vector through attention without drowning the question. A trained copy of the same small encoder learns this against your frozen passage vectors, so the index never changes.

<p align="center">
  <a href="docs/explainer.html"><img alt="Animation of one real MTRAG conversation. The new question is 'What was its religion?'. Built from the question alone, the query vector ranks the right passage 618th; averaging the whole chat, 3rd; HintWeave's pooling, 2nd; the trained encoder, 1st." src="docs/assets/explainer-preview.svg" width="860"></a>
</p>

The [interactive explainer](docs/explainer.html) walks through three real conversations: hover a token to see what it attends to. Open it from a clone; GitHub shows only the preview above.

## Benchmarks

<p align="center">
  <img alt="Full TopiOCQA leaderboard as ranked bars. Recall@10 and Recall@100: HintWeave v0.4.0 full system 83.8 and 91.4, ConvSearch-R1 72.0 and 86.3, CHIQ-Fusion 61.6, AdaQR 61.3 and 79.9, HintWeave V27 60.5 and 82.6, HintWeave V27 int8 60.6 and 82.5, ADACQR 58.4 and 75.0, QRACDR 57.1 and 75.8, RETPO 49.6 and 68.7, ConvDR 43.5 and 61.1, LLM4CS 43.3, convANCE 43.0 and 71.0, question only 7.8 and 14.8." src="docs/assets/leaderboard.svg" width="900">
</p>

**The full system (v0.4.0).** On full TopiOCQA (all 2,514 official development turns, 25.7M Wikipedia passages), HintWeave puts the right passage in its top 10 on 83.8% of turns, 11.8 points above ConvSearch-R1, which runs a 3B language model on every turn, and its top 100 on 91.4% (ConvSearch-R1: 86.3). It ranks the right passage first on 49.3% of turns, almost twice the encoder alone. On MTRAG, never used in training, Hits@1 rises from 32.1% to 38.1% and Recall@10 from 47.3% to 53.2% ([report](reports/topiocqa-full-v040.json)).

| Full TopiOCQA | Hits@1 | Hits@1, any human's answer | Recall@10 | Recall@100 |
|---|---:|---:|---:|---:|
| **v0.4.0 full system** | **49.28%** | **65.63%** | **83.81%** | **91.37%** |
| V27 encoder alone | 25.34% | 34.17% | 60.46% | 82.62% |

| Time per search, 131 candidates | |
|---|---:|
| Encoder alone (V27), CPU | ~10 ms |
| **Full system, laptop GPU** (PyTorch, fp16, batch 64) | **261 ms** |
| Full system, laptop CPU (PyTorch, 5 threads) | 437 ms |
| Full system, laptop CPU (this repo's Rust tool, ONNX fp32, 5 threads) | 1.04 s |

The PyTorch timings use the research serving code; this repository ships the Rust and ONNX path. All scores were computed in fp16 on the GPU, and the fp32 ONNX exports match PyTorch to within 1e-5.

**How the full system ranks.** The encoder's top 100 are pruned to those within 0.20 cosine of the first, and same-article passages within 5 ids of the best ones and of the previous three turns' picks are added (about 130 candidates). A pre-screen, a 3-layer copy of the reranker that reads the conversation once (17.5M parameters used), keeps its best 24 plus the encoder's first 8. The reranker (MiniLM-L6 cross-encoder, 22.7M) scores those. Every stage adds a prior of `14 * cosine + 1.75 * bonus`, the bonus being 1 when the passage's article is the article of the system's first pick at one of the previous three turns.

**The encoder alone.** On the same benchmark, the V27 encoder by itself beats QRACDR, ADACQR, ConvDR, ChatGPT rewriting (LLM4CS) and a 7B rewriter (RETPO) with no language model in the loop, and sits within one point of AdaQR, which runs a 7B model on every turn. Its Recall@100 of 82.6 is second only to ConvSearch-R1, which runs a 3B model on every turn. Published systems search their own indexes (mostly ANCE, 125M parameters), so treat this as a reference, not a like-for-like race. Published numbers come from the ConvSearch-R1 (EMNLP 2025) and DiSCo (SIGIR 2025) papers; ConvDR and QRACDR as reported by their authors.

**The history is what does it.** Same encoder, same 25.7M passages, with and without the conversation ([report](reports/topiocqa-full-v27.json)):

| What the query encoder reads | FP32 Recall@10 | INT8 Recall@10 | FP32 Recall@100 |
|---|---:|---:|---:|
| Final question alone | 8.55% | 8.47% | 15.35% |
| Conversation and final question | **60.46%** | **60.58%** | **82.62%** |

**Held out.** On MTRAG, a benchmark HintWeave never trained on (777 tasks, four collections), it also beats a human-written rewrite of each question: Recall@10 .472 against .430.

**What changed from v0.2.0.** A learning-rate sweep showed V21 trained with steps that were too small. Training the same recipe with 10x larger steps gained about 3 points on TopiOCQA but lost about 3 on MTRAG, so V27 averages the weights of the two models, half and half. The average keeps the gain and gives back most of the MTRAG loss. Across three training seeds, full TopiOCQA Recall@10 rose by 4.09 points on average (+3.78, +4.22, +4.26), and every interval clears zero. The trade: MTRAG Recall@10 is 0.58 points lower on average (-0.29, -1.10, -0.36). The int8 export is level with fp32 (+0.12).

| Release | Experiment | FP32 Recall@10 | INT8 Recall@10 |
|---|---|---:|---:|
| **v0.4.0** | V27 + R12 reranker cascade | **83.81%** | n/a: the reranker stays fp32 |
| v0.3.0 | V27 | 60.46% | 60.58% |
| v0.2.0 | V21 | 56.68% | 56.28% |
| v0.1.0 | V20 | 55.65% | 55.49% |

## Quick start

**Python, with the released model.** Python 3.11 or newer. The demo downloads the pinned release and ranks five passages:

```sh
git clone https://github.com/ron2111/hintweave.git && cd hintweave
python -m pip install -r space/requirements.txt
(cd space && python -c 'from app import search; print(search("The printer has a paper jam.", "How do I clear it?")[1][0])')
```

To encode your own conversation, [`examples/query.py`](examples/query.py) runs the int8 encoder with ONNX Runtime and prints the normalized 384-dimensional vector. Score it by dot product against passage vectors from `sentence-transformers/all-MiniLM-L6-v2`:

```sh
hf download rohan21s/hintweave --revision v0.4.0 --local-dir hintweave-model
python examples/query.py hintweave-model "How do I clear it?" --history "The printer has a paper jam."
```

**Rerank with the full system.** Give the Rust tool your search's hits and it ranks them as the benchmark did: margin, same-article neighbours, article bonus and the cascade. Each request is

```json
{"history": ["earlier turn", "..."], "question": "the new question",
 "hits": [{"id": 1234, "title": "Article", "text": "Article [SEP] passage text", "cosine": 0.71}],
 "nearby": [{"id": 1230, "title": "Article", "text": "...", "cosine": 0.52}],
 "previous": [[{"id": 987, "title": "Earlier article"}]]}
```

`hits` are the encoder's top 100, best first; `nearby` holds every other passage within 5 ids of a hit or of a previous pick, with its cosine to the same query vector; `previous` holds the tool's first 3 ids at each earlier turn, latest first. The reply is `{ids, scores}`, best first. A request with `passages` and `prior` instead runs the cascade over those passages only. It needs ONNX Runtime 1.24 or newer:

```sh
hf download rohan21s/hintweave --revision v0.4.0 --include "reranker/*" --local-dir hintweave-model
ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib cargo run --release --locked --features pipeline \
  --manifest-path tools/encode/Cargo.toml -- rerank hintweave-model/reranker requests.json 5 hintweave-model/reranker/prescreen
```

**Rust library and CLI.** No model download; the examples use original fixtures:

```sh
cargo test --locked
cargo run --locked -- enrich examples/request.json checkpoints/weighted-recency.json
```

## Model details

| | |
|---|---|
| Release | v0.4.0: encoder V27 (seed 13, unchanged from v0.3.0) and reranker cascade R12 |
| Architecture | MiniLM-L6 query tower, 22.7M parameters, 384 dimensions |
| Files | `model.safetensors` (91 MB), `onnx/fp32/model.onnx`, `onnx/int8/model.onnx` (23 MB), `tokenizer.json` |
| Passage side | unchanged `sentence-transformers/all-MiniLM-L6-v2` vectors |
| Input | history turns joined with `[SEP]`, then the question; up to 256 tokens, newest text kept on overflow |
| Pooling | mean of the question and special-token states, L2-normalized |
| Training | TopiOCQA and MultiDoc2Dial with a cross-encoder teacher over hard negatives, 4 epochs, against frozen passage vectors; the weights average two such runs at learning rates 2e-5 and 2e-4 |
| Reranker | MiniLM-L6 cross-encoder (R11, 22.7M parameters), trained on TopiOCQA with same-article neighbours among the negatives; `reranker/model.onnx`, fp32, 91 MB |
| Pre-screen | a copy of the reranker cut after layer 3 with an exit head, trained to copy its ranking; `reranker/prescreen/chat.onnx` reads the conversation once and `model.onnx` each passage, fp32 |
| Evaluated use | English conversational retrieval |

For a reproducible deployment, pin the release tag and pick one export; the FP32 and INT8 graphs implement the same interface. [`release.json`](release.json) records every file's SHA-256, and the [model card](https://huggingface.co/rohan21s/hintweave) lists data sources and their terms.

## Status and license

A research release: the evaluated numbers above are what it promises. Code is [Apache-2.0](LICENSE); the model card lists each dataset's own terms. Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).
