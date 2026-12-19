---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
base_model_relation: finetune
language: [en]
library_name: onnx
pipeline_tag: sentence-similarity
tags: [conversational-retrieval, conversational-search, query-encoder, onnx]
---
# HintWeave

**Conversational retrieval for the all-MiniLM-L6-v2 index you already have.** HintWeave encodes a conversation and its final question into one 384-dimensional query vector. Search it against your existing passage vectors: no re-indexing, no rewriting model. v0.4.0 adds a reranker cascade that reads the conversation beside each candidate, with no LLM in the loop.

| **83.8% Recall@10** | **49.3% Hits@1** | **0.26 s** | **63M params** |
|:---:|:---:|:---:|:---:|
| on full TopiOCQA, 25.7M passages; ConvSearch-R1 with a 3B LLM: 72.0 | right passage ranked first, up from 25.3% | per search on a laptop GPU; ~10 ms for the encoder alone | in all, and no LLM in the loop |

## Try a follow-up question

What does “it” refer to in **“How do I clear it?”** The v0.3.0 INT8 encoder (V27, seed 13) gives these top matches over the same five help passages.

| Earlier turn | First passage retrieved | Cosine |
|---|---|---:|
| None | Browser cache: clear stored website data | 0.404 |
| “The printer has a paper jam.” | Printer paper jam: remove the trapped sheet | 0.654 |

[Run this example or enter your own passages](https://huggingface.co/spaces/rohan21s/hintweave)

## How history changes the ranking

[![Animated walkthrough of the question “What was its religion?” showing the labeled passage moving from rank 618 with the question alone to rank 1 with the trained encoder.](https://raw.githubusercontent.com/ron2111/hintweave/v0.4.0/docs/assets/explainer-preview.svg)](https://rohan21s-hintweave.static.hf.space/explainer.html)

[Explore three conversations and inspect token attention](https://rohan21s-hintweave.static.hf.space/explainer.html)

![Full TopiOCQA leaderboard: HintWeave v0.4.0 full system 83.8 Recall@10 and 91.4 Recall@100, ahead of ConvSearch-R1 (72.0 and 86.3); HintWeave V27 alone 60.5 and 82.6](https://raw.githubusercontent.com/ron2111/hintweave/v0.4.0/docs/assets/leaderboard.svg)

## Results

**Full system (v0.4.0).** Full TopiOCQA, all 2,514 official development turns searched against 25.7M Wikipedia passages ([report](https://github.com/ron2111/hintweave/blob/v0.4.0/reports/topiocqa-full-v040.json)):

| | Hits@1 | Hits@1, any human's answer | Recall@10 | Recall@100 | MTRAG Hits@1 | MTRAG Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| **V27 + R12 cascade** | **49.28%** | **65.63%** | **83.81%** | **91.37%** | **38.10%** | **53.18%** |
| V27 encoder alone | 25.34% | 34.17% | 60.46% | 82.62% | 32.05% | 47.31% |

ConvSearch-R1, which runs a 3B model on every turn, reports 72.0 Recall@10 and 86.3 Recall@100. Time per search over about 130 candidates: 261 ms on a laptop GPU (PyTorch, fp16), 437 ms on a laptop CPU (PyTorch, 5 threads), 1.04 s with the repository's Rust tool (ONNX fp32, 5 threads). The encoder's candidates within 0.20 cosine of its first, plus same-article neighbours, go to a 3-layer pre-screen, which keeps 24 plus the encoder's first 8 for the reranker; every stage adds `14 * cosine + 1.75 * bonus`, the bonus marking the article the conversation was just on. Usage is in the [repository](https://github.com/ron2111/hintweave/tree/v0.4.0#quick-start).

**Encoder alone.**

Full TopiOCQA, all 2,514 official development turns searched against 25.7M Wikipedia passages:

| What the query encoder reads | FP32 Recall@10 | INT8 Recall@10 | FP32 Recall@100 |
|---|---:|---:|---:|
| Final question alone | 8.55% | 8.47% | 15.35% |
| Conversation and final question | **60.46%** | **60.58%** | **82.62%** |

- Beats QRACDR (57.1), ADACQR (58.4), ConvDR (43.5), ChatGPT rewriting with LLM4CS (43.3) and a 7B rewriter with RETPO (49.6) with no language model in the loop, and sits within one point of AdaQR (61.3), which runs a 7B model per turn. Published systems search their own indexes, so this is a reference, not a like-for-like comparison.
- On MTRAG, never used in training (777 tasks), Recall@10 .472 against .430 for a human-written rewrite of each question.
- Against v0.2.0 (V21), three training seeds gain 4.09 Recall@10 points on average on full TopiOCQA (+3.78, +4.22, +4.26). MTRAG Recall@10 is 0.58 points lower on average (-0.29, -1.10, -0.36).

Recall@10 measures the share of turns where a labeled passage appears in the first ten results. With conversation history, FP32 Recall@10 was 62.44% on first turns (205), 61.16% on topic switches (672), and 60.32% on returns to an old topic (126). These are selected slices of the development set. [Versioned evaluation report](https://github.com/ron2111/hintweave/blob/v0.3.0/reports/topiocqa-full-v27.json)

## Usage

The ONNX exports return token states. Pool the question's tokens and normalize, as the [CPU example](https://github.com/ron2111/hintweave/blob/v0.3.0/examples/query.py) does:

```sh
git clone --depth 1 --branch v0.3.0 https://github.com/ron2111/hintweave.git
cd hintweave
python -m pip install huggingface_hub onnxruntime tokenizers numpy
hf download rohan21s/hintweave tokenizer.json onnx/int8/model.onnx --revision v0.3.0 --local-dir hintweave-model
python examples/query.py hintweave-model "How do I clear it?" --history "The printer has a paper jam."
```

1. Join the history turns with ` [SEP] `, then append the question. Use up to 256 tokens and keep the newest text on overflow.
2. Average the hidden states of the question's tokens and the special tokens, then L2-normalize.
3. Score by dot product against passage vectors from `sentence-transformers/all-MiniLM-L6-v2`.

The command prints one unit-length vector of 384 floats. Use the Space above to see ranked passages directly.

## Compatibility and limitations

- Build the passage index with the original all-MiniLM-L6-v2 encoder, mean pooling and L2 normalization. Matching vector dimensions alone does not establish compatibility.
- The tokenizer keeps the newest text within a 256-token window. An early turn that identifies the subject can fall outside the window.
- Both rankings in the Space use cosine scores for ordering candidates within a search. A score is not a probability that the passage answers the question.
- Evaluation covers English conversations. Measure retrieval quality on representative follow-ups and topic changes before using the encoder with a new collection.

## Files

| File | Size | Use |
|---|---:|---|
| `model.safetensors`, `config.json` | 91 MB | PyTorch weights (BERT, 6 layers, 384 hidden) |
| `onnx/fp32/model.onnx` | 90 MB | ONNX Runtime, full precision |
| `onnx/int8/model.onnx` | 23 MB | ONNX Runtime, dynamic int8 |
| `tokenizer.json` | | MiniLM tokenizer |
| `reranker/model.onnx`, `reranker/tokenizer.json` | 91 MB | the reranker (R11), a MiniLM-L6 cross-encoder, fp32 |
| `reranker/prescreen/chat.onnx`, `model.onnx`, `tokenizer.json` | 62 MB, 70 MB | the pre-screen: the conversation read once, then each passage |
| `release.json`, `SHA256SUMS` | | file digests for pinning |

## Training

The query tower starts from MiniLM-L6 and trains against frozen passage vectors with a cross-encoder teacher over hard negatives, for four epochs, on TopiOCQA and MultiDoc2Dial. The released weights average two such runs, one at learning rate 2e-5 and one at 2e-4: the larger rate gains more on TopiOCQA, and the average keeps most of that gain while staying closer to the base model on unseen data. The passage side is untouched. The reranker starts from cross-encoder/ms-marco-MiniLM-L6-v2, is fine-tuned on MultiDoc2Dial train, the synthetic follow-up chats and TopiOCQA train, then on TopiOCQA train with same-article neighbouring passages among the negatives; the pre-screen copies its first three layers and learns to copy its ranking. English conversational retrieval is the evaluated use case; other languages and other passage encoders need their own evaluation.

## Sources and attribution

- The query base and passage encoder are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
- Training uses MultiDoc2Dial, including constructed follow-up examples, and TopiOCQA. MultiDoc2Dial lists CC BY 3.0. Underlying documents have their own terms. [MultiDoc2Dial](https://multidoc2dial.github.io/)
- TopiOCQA training uses the [original retriever training split](https://zenodo.org/records/6151011) listed as CC0 and [DPR retriever results](https://zenodo.org/records/6153434) listed as CC BY 4.0. The separate TopiOCQA dialogue distribution on Zenodo lists CC BY 4.0. The authors' GitHub and Hub distributions list CC BY-NC-SA 4.0. [Zenodo record](https://zenodo.org/records/6193037) · [Authors' repository](https://github.com/McGill-NLP/topiocqa)
- The teacher's starting checkpoint, and the reranker and pre-screen released from v0.4.0, start from [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0), trained on MS MARCO. Its data carries a research-use notice. [MS MARCO terms](https://microsoft.github.io/msmarco/Notice.html)
- MTRAG provided held-out evaluation data. [IBM MTRAG, Apache-2.0](https://github.com/IBM/mt-rag-benchmark)

The release contains query weights and runtime assets. Source passages, labels, and the training pipeline remain with their respective projects or in the research workspace.

## Citing this release

For reproducible comparisons, cite [HintWeave v0.4.0 (V27 + R12)](https://github.com/ron2111/hintweave/releases/tag/v0.4.0) and say whether you used the encoder alone (FP32 or INT8) or the full system, the passage encoder, and the collection searched.
