# Results summary

## Phase 1 - Transformers from scratch

| Model | Params | Task metric |
|---|---|---|
| Encoder-only (BERT-style) | 1.94M | test accuracy 0.833, macro-F1 0.830 (majority 0.348) |
| Decoder-only (GPT-style) | 6.23M | test perplexity 161.8 (uniform 12000) |
| Encoder-decoder (T5-style) | 7.63M | ROUGE-L 0.209 (lead-1 baseline 0.229) |

## Phase 2 - Retrieval

| config | chunks | section@1 | section@3 | section@5 | section@10 | chunk@1 | chunk@5 | chunk@10 | paper@5 | mrr |
|---|---|---|---|---|---|---|---|---|---|---|
| w200 | dense | 2734 | 0.350 | 0.625 | 0.683 | 0.758 | 0.212 | 0.537 | 0.688 | 0.917 | 0.373 |
| w200 | dense + papers | 2734 | 0.396 | 0.642 | 0.717 | 0.817 | 0.237 | 0.512 | 0.721 | 1 | 0.396 |
| w200 | dense + papers + sections x1.25 | 2734 | 0.521 | 0.667 | 0.767 | 0.892 | 0.312 | 0.662 | 0.821 | 1 | 0.468 |
| w200 | bm25 | 2734 | 0.475 | 0.713 | 0.821 | 0.908 | 0.375 | 0.750 | 0.883 | 0.971 | 0.544 |
| w200 | bm25 + papers | 2734 | 0.458 | 0.800 | 0.887 | 0.938 | 0.375 | 0.771 | 0.917 | 1 | 0.560 |
| w200 | bm25 + papers + sections x1.25 | 2734 | 0.533 | 0.825 | 0.887 | 0.938 | 0.425 | 0.771 | 0.917 | 1 | 0.589 |
| w200 | hybrid | 2734 | 0.525 | 0.650 | 0.771 | 0.879 | 0.362 | 0.750 | 0.833 | 0.971 | 0.515 |
| w200 | hybrid + papers | 2734 | 0.512 | 0.696 | 0.817 | 0.988 | 0.362 | 0.783 | 0.929 | 1 | 0.536 |
| w200 | hybrid + papers + sections x1.25 | 2734 | 0.562 | 0.771 | 0.867 | 0.988 | 0.388 | 0.833 | 0.929 | 1 | 0.584 |
| w200 | hybrid + papers + sections x1.05 | 2734 | 0.537 | 0.721 | 0.817 | 0.988 | 0.362 | 0.783 | 0.929 | 1 | 0.554 |
| w120 | dense | 4700 | 0.446 | 0.633 | 0.658 | 0.733 | 0.300 | 0.588 | 0.675 | 0.917 | 0.420 |
| w120 | hybrid + papers + sections x1.25 | 4700 | 0.550 | 0.771 | 0.829 | 0.938 | 0.425 | 0.733 | 0.871 | 1 | 0.570 |
| w320 | dense | 1820 | 0.200 | 0.500 | 0.683 | 0.842 | 0.087 | 0.562 | 0.812 | 0.917 | 0.300 |
| w320 | hybrid + papers + sections x1.25 | 1820 | 0.562 | 0.833 | 0.933 | 0.988 | 0.400 | 0.908 | 0.963 | 1 | 0.602 |
| w200_minilm | dense | 2734 | 0.233 | 0.442 | 0.467 | 0.579 | 0.075 | 0.250 | 0.375 | 0.954 | 0.148 |
| w200_minilm | hybrid + papers + sections x1.25 | 2734 | 0.487 | 0.658 | 0.683 | 0.887 | 0.275 | 0.525 | 0.721 | 1 | 0.397 |

Fallback threshold 0.640 (calibrated on the dev set); on the test benchmark the retrieval guardrail alone blocks 33% of out-of-scope questions and 0% of answerable ones.

## Phase 3 - QLoRA

- instruction data: 599 examples (539 train / 60 val), types {'qa': 428, 'synthesis': 82, 'refusal_missing_paper': 54, 'refusal_off_topic': 35}, teacher Qwen/Qwen2.5-7B-Instruct
- QLoRA (4-bit NF4 + double quant) on Qwen/Qwen2.5-1.5B-Instruct: r=16, alpha=32, targets q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj; trainable 18,464,768 (2.04%); 58 steps in 40.2 min on Tesla T4; final train loss 0.20187388360500336, val loss 0.2925240397453308

# Base RAG vs QLoRA RAG (same benchmark, retriever and threshold)

| Metric | BASE: Qwen/Qwen2.5-1.5B-Instruct | LORA: Qwen/Qwen2.5-1.5B-Instruct + LoRA(adapter) | Δ (LoRA - Base) |
|---|---|---|---|
| Citation format compliance (raw LLM output) | 0.565 | 0.978 | +0.413 (better) |
| Citation validity (cites retrieved excerpts) | 0.859 | 1.000 | +0.141 (better) |
| [PaperID, Sec] citation precision | 0.427 | 0.662 | +0.235 (better) |
| Paper-level citation precision | 0.872 | 1.000 | +0.128 (better) |
| Gold-paper citation recall | 0.872 | 0.987 | +0.115 (better) |
| Claim support rate (verifier faithfulness) | 0.494 | 0.789 | +0.295 (better) |
| Cross-paper conflation rate | 0.009 | 0.000 | -0.009 (better) |
| Final-answer citation precision (after guardrail) | 0.573 | 0.662 | +0.090 (better) |
| Answers needing post-hoc citation repair | 0.487 | 0 | -0.487 (better) |
| ROUGE-L vs reference | 0.343 | 0.380 | +0.037 (better) |
| BERTScore F1 | 0.807 | 0.824 | +0.017 (better) |
| LLM-judge faithfulness (1-5) | 4.487 | 4.316 | -0.171 (worse) |
| LLM-judge citation accuracy (1-5) | 4.846 | 4.789 | -0.057 (worse) |
| LLM-judge relevance (1-5) | 4.897 | 4.789 | -0.108 (worse) |
| False refusal rate (answerable) | 0.025 | 0.050 | +0.025 (worse) |
| Refusal accuracy (out-of-scope) | 0.833 | 1 | +0.167 (better) |
| Latency (s / query) | 2.073 | 1.445 | -0.628 (better) |