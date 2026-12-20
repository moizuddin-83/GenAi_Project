# Academic Research Copilot - DS462 Track 1

End-to-end, domain-specific GenAI system over **40 open-access arXiv papers on retrieval augmentation and
parameter-efficient adaptation of LLMs**:

| Phase | What is built | Where |
|---|---|---|
| 1 Foundations | Encoder-only (BERT-style) topic classifier, Decoder-only (GPT-style) LM, Encoder-Decoder (T5-style) TL;DR generator - all from scratch in PyTorch | `phase1_transformers/` |
| 2 Knowledge grounding | PDF ingestion -> section-aware chunks -> bge-small + FAISS + BM25 hybrid retrieval -> Qwen2.5-1.5B-Instruct with `[PaperID, Section]` citations, similarity-threshold fallback, claim-level citation verification | `phase2_rag/` |
| 3 Model adaptation | 599-example instruction dataset -> 4-bit QLoRA (PEFT + bitsandbytes) -> Base vs LoRA ablation on the same benchmark | `phase3_peft/` |

## Run it (Kaggle, no local setup)

1. Upload `kaggle/full/research_copilot.ipynb` to Kaggle (*Create -> New Notebook -> File -> Import Notebook*).
2. Settings: **Accelerator = GPU T4 x2**, **Internet = On** (needs a phone-verified Kaggle account).
3. *Run All*. The full run takes about 2-3 hours. Set `QUICK = True` in the first code cell for a ~20-minute smoke test.

The notebook writes this repository to disk with `%%writefile` cells, downloads the data, runs all three phases
and saves everything to `/kaggle/working/research_copilot/outputs/` plus `research_copilot_submission.zip`.

Running the scripts directly (any CUDA machine): `pip install -r requirements.txt`, then follow the order of the
notebook cells (`scripts/fetch_data.py` -> `phase1_transformers/train_*.py` -> `phase2_rag/ingest.py` -> ...).

## Results (full Kaggle run, 2x Tesla T4)

All numbers below come from one run of `kaggle/full/research_copilot.ipynb`; the light outputs (metrics, plots,
generations, the instruction dataset, the run log) are in `outputs/`, together with the trained weights: the
Phase 1 checkpoints (`outputs/phase1/{encoder,decoder,seq2seq}/*.pt`) and the Phase 3 QLoRA adapter
(`outputs/phase3/adapter/`, load it on Qwen/Qwen2.5-1.5B-Instruct with `peft`). `python report/make_tables.py outputs` turns
`outputs/` into the LaTeX tables and figures used by `report/ieee_report.tex`.

**Phase 1 - from-scratch Transformers** (`outputs/phase1/`, loss curves and samples per model)

| Model | Params | Test result | Baseline |
|---|---|---|---|
| Encoder-only topic classifier (NLP / CV / ML) | 1.94M | accuracy 0.833, macro-F1 0.830 | majority class 0.348 |
| Decoder-only LM on abstracts | 6.23M | perplexity 161.8 | uniform over 12k vocab |
| Encoder-decoder TL;DR (SciTLDR) | 7.63M | ROUGE-L 0.209 | first sentence of abstract 0.229 |

The TL;DR model does not beat the lead-1 baseline: with ~2k training pairs and a word-level vocabulary it learns
the domain register but often repeats phrases (see `outputs/phase1/seq2seq/samples.md`).

**Phase 2 - retrieval** (40 answerable questions, gold = chunks containing verbatim evidence; `outputs/phase2/`)

| Retriever (200-word chunks unless noted) | Section Recall@5 | Chunk Recall@5 | MRR |
|---|---|---|---|
| Dense (bge-small) | 0.683 | 0.537 | 0.373 |
| Dense (MiniLM) | 0.467 | 0.250 | 0.148 |
| BM25 (from scratch) | 0.821 | 0.750 | 0.544 |
| Hybrid (RRF) | 0.771 | 0.750 | 0.515 |
| Hybrid + paper routing + section intent | 0.867 | 0.833 | 0.584 |
| Same, 320-word chunks | **0.933** | **0.908** | **0.602** |

The similarity-threshold fallback (0.64, calibrated on a separate dev set) never blocks an answerable test question;
it catches 2 of 6 out-of-scope questions by itself, and the model's own refusal catches the rest.

**Phase 3 - QLoRA** (599 instruction examples: 428 QA, 82 related-work, 89 refusals; same 46-question benchmark)

| Metric (raw model output) | Base Qwen2.5-1.5B | + QLoRA |
|---|---|---|
| Citation format compliance | 0.565 | **0.978** |
| `[PaperID, Section]` citation precision | 0.427 | **0.662** |
| Claim support (verifier) | 0.494 | **0.789** |
| Answers needing post-hoc citation repair | 0.487 | **0** |
| ROUGE-L / BERTScore F1 | 0.343 / 0.807 | **0.380 / 0.824** |
| Refusal accuracy, out-of-scope | 0.833 | **1.000** |
| False refusals, answerable | **0.025** | 0.050 |
| LLM judge (Qwen2.5-7B) faithfulness, 1-5 | **4.49** | 4.32 |

r=16, alpha=32, all attention and MLP projections, 2.04% trainable, 2 epochs, final val loss 0.29.
93 of the 599 examples were longer than the 2,048-token training window and were skipped by the trainer.
The 7B judge slightly prefers the base model while the claim-level verifier strongly prefers the adapter;
`outputs/phase3/error_analysis.md` lists each model's failure cases and `outputs/eval/*/judge.jsonl` the judge's
per-question scores, so the disagreement can be inspected.

Known weakness of the data: 33 of the 54 "missing paper" refusal examples were built with no excerpts at all
(the filter that removes the named paper's chunks also removed every chunk that mentions its name), so they
teach an easy case. The review sheet marks them.

**Verification of the validation split** (required by the handout): `outputs/phase3/sft/val_review_sheet.xlsx`
puts each of the 60 validation examples next to the passage its answer must come from. An AI assistant (Claude)
first suggested a verdict, a reason and a corrected answer for every row (`ai_precheck.json`); Moiz, Hassan and
Saad each checked 20 rows against the passages and signed them (Reviewer column): 40 correct, 17 fixed, 3 removed
(the reasons are in the Notes column).
`python phase3_peft/apply_review.py` checks that corrected answers keep valid `[PaperID, Section]` tags and
writes `val_verified.jsonl` (57 examples) and the filled `val_for_manual_review.csv`.
The adapter in `outputs/phase3/adapter/` was trained before this review, on the unreviewed split.

## Architecture

```
                      +-------------------- Phase 2: RAG ---------------------------------------------+
arXiv API + PDFs ---> | pdf_parser (PyMuPDF: fonts -> headings -> canonical sections, de-noising)     |
  (fetch_data.py)     | chunker  (sentence-aware, 200 words, 40 overlap, never crosses a section)     |
                      | index    (bge-small-en-v1.5 [CLS] embeddings -> FAISS IndexFlatIP)            |
                      |                                                                               |
 query -------------> | retriever: dense + BM25 (from scratch) -> Reciprocal Rank Fusion              |
                      |            + paper routing ("QLoRA" -> only QLoRA chunks)                     |
                      |            + section intent ("baselines" -> Results, "limitations" -> Discussion)
                      | guardrail: max cosine < calibrated threshold -> "Insufficient evidence"       |
                      | prompts  : context-only system prompt, excerpts tagged [PaperID, Section]     |
                      | llm      : Qwen2.5-1.5B-Instruct  (+ Phase 3 QLoRA adapter)                   |
                      | citations: parse / validate / drop out-of-context citations                   |
                      | verifier : claim-level support + cross-paper conflation detection             |
                      +-------------------------------------------------------------------------------+
Phase 3: chunks -> teacher (Qwen2.5-7B) drafts Q/A + related-work paragraphs -> filters -> 599 examples
         in the exact inference prompt format -> QLoRA (r=16, alpha=32, all attention+MLP projections)
         -> adapter plugged back into the same pipeline -> same 46-question benchmark.
```

## Repository layout

```
data/corpus_papers.json          curated paper list (arXiv ids, short names, aliases for paper routing)
scripts/fetch_data.py            arXiv API + PDFs + BibTeX, Phase 1 abstracts (cs.CL/cs.CV/cs.LG), SciTLDR
common/                          paths, I/O, ROUGE-L (from scratch)
phase1_transformers/
  tokenizer.py                   word-level tokenizer from scratch (special tokens, vocab building)
  layers.py                      embeddings, sinusoidal PE, masks, scaled dot-product + multi-head attention,
                                 FFN, pre-LN residual blocks, cross-attention decoder block
  models.py                      EncoderClassifier, DecoderLM, Seq2SeqTransformer (+ greedy/sampled decoding)
  train_encoder.py / train_decoder.py / train_seq2seq.py
  test_masks.py                  proves causal & padding masks (future tokens / pads cannot leak)
  shape_trace.py                 prints every tensor shape through attention (viva preparation)
phase2_rag/
  pdf_parser.py chunker.py ingest.py embedder.py bm25.py index.py retriever.py
  prompts.py llm.py citations.py verifier.py pipeline.py demo.py app.py (Gradio)
  eval/benchmark.json            46 curated questions (36 single-paper, 4 multi-paper, 6 out-of-scope)
  eval/dev_questions.json        separate dev set used only for threshold calibration
  eval/gold.py                   evidence phrases -> ground-truth chunk IDs for any chunking
  eval/eval_retrieval.py         section/chunk/paper Recall@k, MRR, ablations
  eval/calibrate_threshold.py    fallback threshold on the dev set
  eval/eval_generation.py        format compliance, citation precision/recall/validity, claim support,
                                 conflation, ROUGE-L, BERTScore, refusal accuracy
  eval/judge.py                  LLM-as-a-judge (Qwen2.5-7B) faithfulness / citation / relevance
phase3_peft/
  build_sft_dataset.py           teacher-drafted, filtered, leakage-free instruction data + manual-review CSV
  train_qlora.py                 4-bit NF4 QLoRA with explicit answer-only label masking
  compare.py                     Base vs LoRA table (md/csv/tex), chart, automatic error-case collection
  make_review_sheet.py           validation split -> review workbook (each answer next to its source passage,
                                 optional reviewer assignment and AI pre-check columns)
  apply_review.py                reviewers' verdicts -> val_verified.jsonl + filled review CSV
kaggle/build_notebook.py         builds the self-contained Kaggle notebook from these files
```

## Key design decisions (and why)

* **Pre-LN blocks, shared block for encoder and GPT decoder** - the only difference between BERT-style and
  GPT-style self-attention is the mask, which `test_masks.py` verifies numerically.
* **Abstract from the arXiv API, body from the PDF** - the API abstract is clean; the PDF front matter is dropped.
* **Canonical sections** (Abstract, Introduction, Related Work, Method, Results, Discussion, Conclusion, Appendix)
  make `[PaperID, Section]` citations checkable and enable section-level Recall@k.
* **Chunking-independent gold labels** - benchmark evidence is stored as verbatim phrases and resolved to chunk IDs
  per chunking, so chunk-size ablations use the same ground truth.
* **Two-level uncertainty fallback** - retrieval similarity threshold (calibrated on a separate dev set) and a
  model-level instruction to answer exactly "Insufficient evidence ...".
* **Training data never touches the test set** - benchmark gold chunks and their neighbours are excluded.
* **Same prompt in training and inference** - `phase2_rag/prompts.build_messages` formats both.

## References

* Vaswani et al., *Attention Is All You Need*, 2017; Rush et al., *The Annotated Transformer* (Harvard NLP);
  Karpathy, *minGPT* - consulted for structure; all Phase 1 code was written for this project.
* Lewis et al. 2020 (RAG), Karpukhin et al. 2020 (DPR), Robertson & Zaragoza (BM25), Cormack et al. 2009 (RRF),
  Xiao et al. 2023 (bge / C-Pack), Hu et al. 2021 (LoRA), Dettmers et al. 2023 (QLoRA), Cachola et al. 2020 (SciTLDR).

## Not in this repository

The trained weights (Phase 1 checkpoints `*.pt` and the Phase 3 QLoRA adapter `adapter_model.safetensors`) are too large for GitHub. They are in the submitted ZIP, and running the Kaggle notebook in `kaggle/full` re-creates them.
