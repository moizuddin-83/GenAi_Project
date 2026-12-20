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