# LLM-Based RESTful Web API Service Discovery

## Project Summary

This repository contains my implementation and experimental results for the paper:

**LLM-Based RESTful Web API Service Discovery**

The objective is to retrieve the correct API endpoint for a natural-language query and evaluate retrieval quality using:
- Hit@K
- MRR@K

My work is organized in two notebook pipelines:
- `notebook6df9cb86d7.ipynb` (Phase 1 baseline work)
- `phase2-reranker-hyde.ipynb` (Phase 2 improvements: HyDE + cross-encoder reranking)

---

## Problem Statement

Given a user query such as:
- "weather forecast for a city"

the system should rank API endpoints so that the gold endpoint appears as high as possible in the ranked list.

Evaluation is done on a fixed test set using:
- **Hit@K**: whether the gold endpoint appears in top K
- **MRR@K**: reciprocal rank quality up to K

---

## Method Overview

## Phase 1 (Baseline)

The baseline combines sparse and dense retrieval:
1. BM25 retriever over endpoint text
2. BGE dense retriever
3. RRF fusion (Reciprocal Rank Fusion)

This achieved competitive Hit@20 but relatively low MRR@20.

## Phase 2 (This Notebook)

Phase 2 introduces two major upgrades on top of Phase 1:

1. **HyDE (Hypothetical Document Embeddings)**
- For each query, an LLM generates a synthetic "ideal API description"
- The synthetic document is embedded instead of the raw query
- Motivation: better query-document alignment in embedding space

2. **Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)**
- Retrieve top-50 candidates from hybrid/fusion retrievers
- Score each (query, endpoint_text) pair with a cross-encoder
- Re-rank by cross-encoder scores and return top K

Variants evaluated:
- Hybrid (Phase 1 baseline)
- HyDE + BM25
- Triple fusion (HyDE + BGE + BM25)
- Hybrid + Rerank
- Triple fusion + Rerank (full Phase 2)

---

## Reproduced Final Results

### Full Comparison

| Method | Hit@5 | MRR@5 | Hit@10 | MRR@10 | Hit@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|
| Paper SBERT | 0.4800 | 0.3503 | 0.5600 | 0.3609 | 0.6400 | 0.3668 |
| Paper GPT-4 (target) | 0.6000 | 0.5073 | 0.6600 | 0.5673 | 0.7400 | 0.6773 |
| P1: Hybrid (BM25+BGE) | 0.5800 | 0.4817 | 0.6600 | 0.4927 | 0.7400 | 0.4977 |
| P2: + HyDE hybrid | 0.5200 | 0.4650 | 0.6000 | 0.4770 | 0.6800 | 0.4824 |
| P2: Triple fusion | 0.5400 | 0.4767 | 0.6200 | 0.4857 | 0.7200 | 0.4932 |
| P2: Hybrid + Rerank | 0.7200 | 0.5757 | 0.7600 | 0.5801 | 0.8000 | 0.5827 |
| P2: Triple + Rerank (FULL) | 0.7200 | 0.5740 | 0.7800 | 0.5807 | 0.8000 | 0.5818 |

### Delta vs Paper GPT-4 Best

- Hit@5: +0.1200
- MRR@5: +0.0667
- Hit@10: +0.1200
- MRR@10: +0.0134
- Hit@20: +0.0600
- MRR@20: -0.0955

---

## Key Findings

1. **Strong top-K coverage gains**
- The reranker variants significantly improve Hit@5/10/20 over both paper SBERT and paper GPT-4 values.

2. **Main bottleneck is deep-rank precision**
- Despite higher Hit@20, MRR@20 remains below paper GPT-4.
- This indicates more gold endpoints are inside top-20, but too many are not ranked near position 1.

3. **Reranking is the largest contributor**
- The biggest step-up comes from adding cross-encoder reranking.
- HyDE alone did not help in this run; reranking dominates practical gains.

---

## Why MRR@20 May Still Lag

Likely reasons:
- Candidate set quality: if true endpoint enters candidate list at weak rank, reranker may not always recover top positions.
- Text representation mismatch: endpoint text may under-represent discriminative intent words.
- Reranker operating point: fixed candidate_k and max_length may clip useful context.
- Dataset-specific query style: generated HyDE text may drift from true relevance cues.

---

## Repository / Runtime Setup

## Environment

Recommended environment: Kaggle notebook with GPU (T4 or better).

Python packages used in Phase 2:
- httpx==0.27.2
- groq==0.11.0
- rank_bm25
- sentence-transformers
- torch
- numpy
- tqdm

## Required Inputs / Cache Artifacts

Phase 2 expects Phase 1 outputs:
- `/kaggle/working/cache/endpoints.pkl`
- `/kaggle/working/cache/test_queries.json`
- `/kaggle/working/cache/corpus_embs.npy`

If stored in Kaggle input dataset, copy them to writable cache before execution.

## Secret Configuration

Set Kaggle secret:
- `GROQ_API_KEY`

This is used for HyDE document generation via Groq Llama model.

---

## How to Run

1. Open `phase2-reranker-hyde.ipynb`.
2. Run install/import/config cells.
3. Verify cache artifacts are available in writable cache directory.
4. Run Groq connectivity sanity check.
5. Build/load BM25 and dense retriever assets.
6. Generate or load HyDE cache.
7. Load cross-encoder reranker.
8. Run ablation evaluation.
9. Print final comparison table and save `phase2_results.json`.

Expected runtime:
- Warm cache: ~15-20 minutes
- Cold cache / first model downloads: ~30+ minutes

---

## Output Artifacts

Main output files generated in cache:
- `hyde_docs.json`
- `bm25.pkl`
- `phase2_results.json`

Console output includes:
- full comparison table
- delta vs paper GPT-4 target

---

## Phase 3 Improvement Plan (Suggested)

To close the MRR@20 gap while preserving Hit@20 gains:

1. **Hard-negative reranker fine-tuning**
- Fine-tune reranker on near-miss API pairs from your own corpus.
- Objective: improve top-1/top-3 ordering quality.

2. **Richer endpoint serialization**
- Expand endpoint text with parameter semantics, constraints, auth hints, response schema summaries.
- Better pair text improves cross-encoder signal.

3. **Candidate diversification before rerank**
- Mix lexical-heavy and semantic-heavy candidates with controlled quotas.
- Prevent missing high-intent lexical matches.

4. **Adaptive candidate_k**
- Increase candidate_k for ambiguous queries only.
- Keep runtime manageable while improving difficult cases.

5. **Query intent decomposition**
- Convert query into structured facets (resource, action, filters, response fields).
- Use facets in both retrieval and reranker inputs.

---

## Reproducibility Notes

- Random seeds set in notebook (`SEED = 42`) for Python, NumPy, and Torch.
- Final results may vary slightly across hardware/drivers and model versions.
- First-time model downloads can affect runtime significantly.

---

## Conclusion

This implementation surpasses the paper GPT-4 baseline on Hit@5, Hit@10, and Hit@20, but still trails on MRR@20.

In short:
- **Recall/coverage is solved well** (strong hit metrics)
- **Fine-grained ordering is the remaining challenge** (MRR@20 gap)

The next milestone is to improve ranking precision at the top positions without sacrificing current hit-rate gains.
