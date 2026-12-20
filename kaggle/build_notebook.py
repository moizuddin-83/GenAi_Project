"""Build the self-contained Kaggle notebook from the repository files.

The notebook re-creates the whole repository with %%writefile cells, installs the few missing
packages and runs Phases 1-3 end to end, so it can be run with nothing but "Run All".

Usage: python kaggle/build_notebook.py            -> kaggle/full/  (real run)
       python kaggle/build_notebook.py --demo     -> kaggle/demo/  (demo only, reuses the full run)
       python kaggle/build_notebook.py --quick    -> kaggle/smoke/ (~20 min smoke test)
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md", "requirements.txt", "data/corpus_papers.json",
    "common/__init__.py", "common/paths.py", "common/io.py", "common/text_metrics.py",
    "scripts/fetch_data.py", "scripts/summarize.py",
    "phase1_transformers/__init__.py", "phase1_transformers/tokenizer.py", "phase1_transformers/layers.py",
    "phase1_transformers/models.py", "phase1_transformers/data.py", "phase1_transformers/trainer.py",
    "phase1_transformers/train_encoder.py", "phase1_transformers/train_decoder.py",
    "phase1_transformers/train_seq2seq.py", "phase1_transformers/test_masks.py", "phase1_transformers/shape_trace.py",
    "phase2_rag/__init__.py", "phase2_rag/pdf_parser.py", "phase2_rag/chunker.py", "phase2_rag/ingest.py",
    "phase2_rag/embedder.py", "phase2_rag/bm25.py", "phase2_rag/index.py", "phase2_rag/retriever.py",
    "phase2_rag/prompts.py", "phase2_rag/llm.py", "phase2_rag/citations.py", "phase2_rag/verifier.py",
    "phase2_rag/pipeline.py", "phase2_rag/demo.py", "phase2_rag/app.py",
    "phase2_rag/eval/__init__.py", "phase2_rag/eval/gold.py", "phase2_rag/eval/benchmark.json",
    "phase2_rag/eval/dev_questions.json", "phase2_rag/eval/eval_retrieval.py",
    "phase2_rag/eval/calibrate_threshold.py", "phase2_rag/eval/eval_generation.py", "phase2_rag/eval/judge.py",
    "phase3_peft/__init__.py", "phase3_peft/build_sft_dataset.py", "phase3_peft/train_qlora.py",
    "phase3_peft/compare.py",
]
SECTIONS = {  # first file of a group -> markdown header shown before it
    "README.md": "## 0. Project files\nThe next cells write the modular repository (`phase1_transformers/`, "
                 "`phase2_rag/`, `phase3_peft/`) to disk. Collapse them; the code is identical to the ZIP/GitHub repo.",
    "phase1_transformers/__init__.py": "### Phase 1 - Transformers from scratch",
    "phase2_rag/__init__.py": "### Phase 2 - RAG pipeline",
    "phase2_rag/eval/__init__.py": "### Phase 2 - evaluation",
    "phase3_peft/__init__.py": "### Phase 3 - QLoRA",
}


_CELL = [0]


def _id():
    _CELL[0] += 1
    return f"cell-{_CELL[0]:03d}"


def md(text):
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text, hidden=False):
    meta = {"jupyter": {"source_hidden": True}} if hidden else {}
    return {"cell_type": "code", "id": _id(), "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(quick: bool):
    cells = [md(
        "# DS462 Track 1 - Academic Research Copilot (end-to-end)\n"
        "Phase 1: three Transformers from scratch - Phase 2: section-aware hybrid RAG with `[PaperID, Section]` "
        "citations and an uncertainty fallback - Phase 3: QLoRA adaptation of the generator + Base-vs-LoRA ablation.\n\n"
        "**How to run on Kaggle:** Settings -> Accelerator **GPU T4 x2**, Internet **On** -> *Run All*.\n"
        "Full run: ~2-3 h. Set `QUICK = True` for a ~20 min smoke test. "
        "Everything is saved under `/kaggle/working/research_copilot/outputs` and zipped at the end.")]
    cells.append(code(
        "# ==== Configuration ====\n"
        f"QUICK = {quick}               # True = small/fast smoke test\n"
        "RUN_PHASE1 = True\n"
        "RUN_PHASE2 = True\n"
        "RUN_PHASE3 = True\n"
        "GENERATOR = 'Qwen/Qwen2.5-1.5B-Instruct'  # Phase 2 generator, adapted in Phase 3\n"
        "TEACHER = 'Qwen/Qwen2.5-7B-Instruct'      # drafts Phase 3 instruction data + LLM judge\n"
        "SFT_TARGET = 600                          # instruction examples (handout: 300-800)\n"
        "LORA_EPOCHS = 2\n"
        "LAUNCH_GRADIO = False                     # True in an interactive session -> public demo link (bonus UI)\n"))
    cells.append(code(
        "import os, sys, subprocess, shutil, json, time\n"
        "from pathlib import Path\n"
        "ON_KAGGLE = Path('/kaggle/working').exists()\n"
        "REPO = Path('/kaggle/working/research_copilot') if ON_KAGGLE else Path.cwd() / 'research_copilot'\n"
        f"for d in {sorted({Path(f).parent.as_posix() for f in FILES if '/' in f})!r}:\n"
        "    (REPO / d).mkdir(parents=True, exist_ok=True)\n"
        "os.chdir(REPO)\n"
        "print('repository:', REPO)\n"))
    for f in FILES:
        if f in SECTIONS:
            cells.append(md(SECTIONS[f]))
        text = (ROOT / f).read_text(encoding="utf-8")
        if not text.endswith("\n"):
            text += "\n"
        cells.append(code(f"%%writefile {f}\n{text}", hidden=True))

    cells.append(md("## 1. Environment"))
    cells.append(code(
        "def sh(cmd, check=True):\n"
        "    \"\"\"Run a shell command and stream its output into the notebook.\"\"\"\n"
        "    print(f'$ {cmd}', flush=True)\n"
        "    t0 = time.time()\n"
        "    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    for line in p.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = p.wait()\n"
        "    print(f'[{time.time() - t0:.0f}s, exit {rc}]', flush=True)\n"
        "    if rc and check:\n"
        "        raise RuntimeError(f'command failed: {cmd}')\n"
        "    return rc\n\n"
        "sh('pip install -q faiss-cpu pymupdf peft bitsandbytes bert-score' + (' gradio' if LAUNCH_GRADIO else ''))\n"
        "# Kaggle ships an old torchao that makes PEFT refuse to load adapters; nothing here needs it\n"
        "sh('pip uninstall -y -q torchao', check=False)\n"
        "os.environ.update({'RC_DATA_DIR': '/tmp/rc_data' if ON_KAGGLE else str(REPO / 'data'),\n"
        "                   'RC_OUTPUT_DIR': str(REPO / 'outputs'), 'PYTHONUNBUFFERED': '1', 'TQDM_DISABLE': '1',\n"
        "                   'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'TOKENIZERS_PARALLELISM': 'false',\n"
        "                   'TRANSFORMERS_VERBOSITY': 'error', 'TRANSFORMERS_NO_ADVISORY_WARNINGS': '1'})\n"
        "if ON_KAGGLE:\n"
        "    os.environ['HF_HOME'] = '/tmp/hf_cache'   # large model downloads stay out of /kaggle/working\n"
        "DATA, OUT = Path(os.environ['RC_DATA_DIR']), Path(os.environ['RC_OUTPUT_DIR'])\n"
        "Q = '--quick' if QUICK else ''\n"
        "sh('nvidia-smi --query-gpu=name,memory.total --format=csv', check=False)\n"
        "sh(\"python -c \\\"import torch, transformers, peft, faiss, pymupdf; print('torch', torch.__version__, "
        "'| transformers', transformers.__version__, '| peft', peft.__version__, '| faiss', faiss.__version__, "
        "'| cuda', torch.cuda.is_available())\\\"\")\n\n"
        "from IPython.display import Image, Markdown, display\n"
        "def show_img(p, width=900):\n"
        "    if Path(p).exists(): display(Image(filename=str(p), width=width))\n"
        "def show_md(p):\n"
        "    if Path(p).exists(): display(Markdown(Path(p).read_text(encoding='utf-8')))\n"))

    cells.append(md("## 2. Data: 40 arXiv papers (PDF + BibTeX) and Phase 1 toy datasets"))
    cells.append(code("sh(f'python scripts/fetch_data.py {Q}')\n"))

    cells.append(md("## 3. Phase 1 - Encoder-only, Decoder-only and Encoder-Decoder Transformers from scratch\n"
                    "Mask unit tests and a tensor-shape trace first, then training with loss curves and sanity checks."))
    cells.append(code(
        "if RUN_PHASE1:\n"
        "    sh('python phase1_transformers/test_masks.py')\n"
        "    sh('python phase1_transformers/shape_trace.py')\n"
        "    for script in ('train_encoder', 'train_decoder', 'train_seq2seq'):\n"
        "        sh(f'python phase1_transformers/{script}.py {Q}')\n"))
    cells.append(code(
        "for m in ('encoder', 'decoder', 'seq2seq'):\n"
        "    show_img(OUT / f'phase1/{m}/{m}_loss.png')\n"
        "    show_md(OUT / f'phase1/{m}/samples.md')\n"
        "show_img(OUT / 'phase1/encoder/confusion_matrix.png', 420)\n"))

    cells.append(md("## 4. Phase 2 - Ingestion, indexing, retrieval evaluation and threshold calibration\n"
                    "Chunk-size ablation (120/200/320 words), embedding-model ablation (bge-small vs MiniLM), "
                    "dense vs BM25 vs hybrid, with/without paper+section routing."))
    cells.append(code(
        "if RUN_PHASE2:\n"
        "    for w in ([200] if QUICK else [200, 120, 320]):\n"
        "        sh(f'python phase2_rag/ingest.py --chunk_words {w} --overlap {w // 5}')\n"
        "        sh(f'python phase2_rag/index.py --chunks {DATA}/processed/chunks_w{w}.jsonl --name w{w}')\n"
        "    if not QUICK:\n"
        "        sh(f'python phase2_rag/index.py --chunks {DATA}/processed/chunks_w200.jsonl --name w200_minilm '\n"
        "           '--model sentence-transformers/all-MiniLM-L6-v2')\n"
        "    sh('python phase2_rag/eval/calibrate_threshold.py --index w200')\n"
        "    sh('python phase2_rag/eval/eval_retrieval.py')\n"))
    cells.append(code(
        "show_md(OUT / 'phase2/ingestion_report_w200.md')\n"
        "show_md(OUT / 'phase2/retrieval_ablation.md')\n"
        "show_img(OUT / 'phase2/recall_at_k.png')\n"
        "show_img(OUT / 'phase2/threshold_calibration.png', 650)\n"))
    cells.append(md("### Phase 2 - Base LLM + RAG on the benchmark (citations, faithfulness, refusals)"))
    cells.append(code(
        "LIMIT = ' --limit 12' if QUICK else ''\n"
        "if RUN_PHASE2:\n"
        "    sh(f'python phase2_rag/eval/eval_generation.py --tag base --model {GENERATOR} --bertscore{LIMIT}')\n"
        "show_md(OUT / 'eval/base/metrics.md')\n"))

    cells.append(md("## 5. Phase 3 - Instruction data curation, QLoRA training, Base vs LoRA ablation"))
    cells.append(code(
        "TEACHER_USED = GENERATOR if QUICK else TEACHER\n"
        "if RUN_PHASE3:\n"
        "    sh(f'python phase3_peft/build_sft_dataset.py --teacher {TEACHER_USED} --target {40 if QUICK else SFT_TARGET}')\n"
        "    sh(f'python phase3_peft/train_qlora.py --model {GENERATOR} --epochs {LORA_EPOCHS}'\n"
        "       + (' --max_steps 4' if QUICK else ''))\n"
        "show_img(OUT / 'phase3/training_loss.png', 700)\n"))
    cells.append(code(
        "if RUN_PHASE3:\n"
        "    sh(f'python phase2_rag/eval/eval_generation.py --tag lora --model {GENERATOR} '\n"
        "       f'--adapter {OUT}/phase3/adapter --bertscore{LIMIT}')\n"
        "    sh(f'python phase2_rag/eval/judge.py --tags base lora --judge {TEACHER_USED}')\n"
        "    sh('python phase3_peft/compare.py')\n"
        "show_md(OUT / 'phase3/comparison.md')\n"
        "show_img(OUT / 'phase3/comparison.png')\n"))

    cells.append(md("## 6. Live demo - normal queries, edge cases, out-of-scope refusals (Base vs QLoRA)"))
    cells.append(code("sh(f'python phase2_rag/demo.py --model {GENERATOR} --adapter {OUT}/phase3/adapter')\n"))
    cells.append(code(
        "if LAUNCH_GRADIO:  # bonus: interactive UI with a public share link\n"
        "    sys.path.insert(0, str(REPO))\n"
        "    from phase2_rag.app import build\n"
        "    build(adapter=str(OUT / 'phase3/adapter')).launch(share=True)\n"))

    cells.append(md("## 7. Summary and packaging"))
    cells.append(code(
        "sh('python scripts/summarize.py')\n"
        "shutil.rmtree(OUT / 'phase3/adapter/_trainer', ignore_errors=True)\n"
        "if ON_KAGGLE:\n"
        "    shutil.copy(DATA / 'corpus/references.bib', OUT / 'references.bib')\n"
        "    shutil.copy(DATA / 'corpus/metadata.jsonl', OUT / 'corpus_metadata.jsonl')\n"
        "    shutil.make_archive('/kaggle/working/research_copilot_submission', 'zip', REPO)\n"
        "    print('zip:', os.path.getsize('/kaggle/working/research_copilot_submission.zip') / 1e6, 'MB')\n"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def build_demo(source_kernel: str):
    """Demo-only notebook: reuses the index and adapter of a finished full run (attached as input)."""
    cells = [md(
        "# DS462 Research Copilot - live demo (no retraining)\n"
        f"Loads the retrieval index and the trained QLoRA adapter from the full run (`{source_kernel}`, attached "
        "as input), so it is ready in about 5 minutes instead of 2-3 hours.\n\n"
        "**For the demo video:** open this notebook in the Kaggle editor, Settings -> Accelerator **GPU T4 x2**, "
        "Internet **On**, then *Run All*.\n"
        "1. Section 2 shows the benchmark comparison and the error analysis (Base RAG vs QLoRA RAG).\n"
        "2. Section 3 runs the scripted demo: normal questions, edge cases and out-of-scope refusals.\n"
        "3. Section 4 has `ask()`: type your own questions live.\n"
        "4. Section 5 prints a public Gradio link to the web UI (interactive sessions only).")]
    cells.append(code(
        "# ==== Configuration ====\n"
        "GENERATOR = 'Qwen/Qwen2.5-1.5B-Instruct'\n"
        "RUN_SCRIPTED_DEMO = True\n"
        "LAUNCH_GRADIO = 'auto'   # 'auto' = only in an interactive session; True / False to force\n"))
    cells.append(code(
        "import os, sys, subprocess, shutil, json, time, glob\n"
        "from pathlib import Path\n"
        "REPO = Path('/kaggle/working/research_copilot')\n"
        f"for d in {sorted({Path(f).parent.as_posix() for f in FILES if '/' in f})!r}:\n"
        "    (REPO / d).mkdir(parents=True, exist_ok=True)\n"
        "os.chdir(REPO)\n"
        "INTERACTIVE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '') == 'Interactive'\n"
        "print('repository:', REPO, '| interactive session:', INTERACTIVE)\n"))
    cells.append(md(SECTIONS["README.md"]))
    for f in FILES:
        if f in SECTIONS and f != "README.md":
            cells.append(md(SECTIONS[f]))
        text = (ROOT / f).read_text(encoding="utf-8")
        if not text.endswith("\n"):
            text += "\n"
        cells.append(code(f"%%writefile {f}\n{text}", hidden=True))

    cells.append(md("## 1. Environment and trained artifacts"))
    cells.append(code(
        "def sh(cmd, check=True):\n"
        "    print(f'$ {cmd}', flush=True)\n"
        "    t0 = time.time()\n"
        "    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    for line in p.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = p.wait()\n"
        "    print(f'[{time.time() - t0:.0f}s, exit {rc}]', flush=True)\n"
        "    if rc and check:\n"
        "        raise RuntimeError(f'command failed: {cmd}')\n"
        "    return rc\n\n"
        "sh('pip install -q faiss-cpu pymupdf peft bitsandbytes gradio')\n"
        "sh('pip uninstall -y -q torchao', check=False)   # old Kaggle torchao breaks PEFT adapter loading\n"
        "os.environ.update({'RC_DATA_DIR': '/tmp/rc_data', 'RC_OUTPUT_DIR': str(REPO / 'outputs'), 'HF_HOME': '/tmp/hf_cache',\n"
        "                   'PYTHONUNBUFFERED': '1', 'TQDM_DISABLE': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',\n"
        "                   'TOKENIZERS_PARALLELISM': 'false', 'TRANSFORMERS_VERBOSITY': 'error'})\n"
        "OUT = Path(os.environ['RC_OUTPUT_DIR'])\n\n"
        "# outputs of the full run, attached as input\n"
        "hits = glob.glob('/kaggle/input/**/outputs/phase2/index_w200/index.faiss', recursive=True)\n"
        "assert hits, 'Attach the output of the full run: Add Input -> Your Work -> DS462 Research Copilot'\n"
        "SRC = Path(hits[0]).parents[2]\n"
        "skip = shutil.ignore_patterns('index_w120', 'index_w320', 'index_w200_minilm', '_trainer', '*.pt')\n"
        "shutil.copytree(SRC, OUT, ignore=skip, dirs_exist_ok=True)\n"
        "print('trained artifacts from', SRC)\n"
        "sh(f'ls -la {OUT}/phase3/adapter {OUT}/phase2/index_w200')\n\n"
        "from IPython.display import Image, Markdown, display\n"
        "def show_img(p, width=900):\n"
        "    if Path(p).exists(): display(Image(filename=str(p), width=width))\n"
        "def show_md(p):\n"
        "    if Path(p).exists(): display(Markdown(Path(p).read_text(encoding='utf-8')))\n"))

    cells.append(md("## 2. Benchmark: Base RAG vs QLoRA RAG (46 questions) and error analysis"))
    cells.append(code(
        "show_md(OUT / 'phase3/comparison.md')\n"
        "show_img(OUT / 'phase3/comparison.png')\n"
        "show_md(OUT / 'phase3/error_analysis.md')\n"))

    cells.append(md("## 3. Scripted demo - normal queries, edge cases, out-of-scope refusals (Base vs QLoRA)"))
    cells.append(code(
        "if RUN_SCRIPTED_DEMO:\n"
        "    sh(f'python phase2_rag/demo.py --model {GENERATOR} --adapter {OUT}/phase3/adapter')\n"))

    cells.append(md("## 4. Ask your own questions\n"
                    "`ask(question)` compares both generators; `task='related_work'` writes a cited related-work "
                    "paragraph on a topic."))
    cells.append(code(
        "sys.path.insert(0, str(REPO))\n"
        "from phase2_rag.index import index_dir\n"
        "from phase2_rag.llm import ChatLLM\n"
        "from phase2_rag.pipeline import ResearchCopilot, format_record\n"
        "LLMS = {'Base': ChatLLM(GENERATOR), 'QLoRA-adapted': ChatLLM(GENERATOR, adapter_path=str(OUT / 'phase3/adapter'))}\n"
        "BOT = ResearchCopilot(index_dir('w200'), llm=LLMS['Base'])\n\n"
        "def ask(question, task='qa', models=('Base', 'QLoRA-adapted'), k=5):\n"
        "    for i, name in enumerate(models):\n"
        "        BOT.llm = LLMS[name]\n"
        "        rec = BOT.ask(question, task=task, k=k)\n"
        "        print(f'--- {name}')\n"
        "        print(format_record(rec, show_contexts=(i == 0)))\n"
        "        print()\n\n"
        "ask('What new data type does QLoRA introduce and why?')\n"))
    cells.append(code("ask('What is the capital of Australia?')   # out of scope -> refusal\n"))
    cells.append(code("ask('parameter-efficient fine-tuning methods such as LoRA, adapters and prompt tuning', "
                      "task='related_work', models=('QLoRA-adapted',))\n"))

    cells.append(md("## 5. Web UI (Gradio)\nIn an interactive session this prints a public *gradio.live* link; open it "
                    "in a new tab for the screen recording."))
    cells.append(code(
        "from phase2_rag.app import build\n"
        "ui = build(llms=LLMS)\n"
        "if LAUNCH_GRADIO is True or (LAUNCH_GRADIO == 'auto' and INTERACTIVE):\n"
        "    ui.launch(share=True)\n"
        "else:  # batch run: start the UI, send one request through it, stop it\n"
        "    try:\n"
        "        from gradio_client import Client\n"
        "        _, local_url, share_url = ui.launch(share=True, prevent_thread_lock=True)\n"
        "        print('local:', local_url, '| share:', share_url)\n"
        "        res = Client(local_url, verbose=False).predict('What new data type does QLoRA introduce?',\n"
        "                                                    'Question answering', 'QLoRA-adapted', 5, api_name='/run')\n"
        "        print('GRADIO TEST OK:', str(res[0])[:300])\n"
        "    except Exception as e:\n"
        "        import traceback; traceback.print_exc()\n"
        "        print('GRADIO TEST FAILED:', repr(e))\n"
        "    finally:\n"
        "        ui.close()\n"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--demo", action="store_true", help="demo-only notebook that reuses a finished full run")
    ap.add_argument("--user", default="izmo2004")
    args = ap.parse_args()
    if args.demo:
        src = f"{args.user}/ds462-research-copilot"
        out = ROOT / "kaggle" / "demo"
        out.mkdir(parents=True, exist_ok=True)
        nb = build_demo(src)
        (out / "research_copilot_demo.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        meta = {"id": f"{args.user}/ds462-research-copilot-demo", "title": "DS462 Research Copilot Demo",
                "code_file": "research_copilot_demo.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [src], "model_sources": []}
        (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"wrote {out} ({len(nb['cells'])} cells), input: {src}")
        return
    variant = "smoke" if args.quick else "full"
    out = ROOT / "kaggle" / variant
    out.mkdir(parents=True, exist_ok=True)
    nb = build(args.quick)
    (out / "research_copilot.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    slug = "ds462-research-copilot" + ("-smoke" if args.quick else "")
    meta = {"id": f"{args.user}/{slug}", "title": slug.replace("-", " ").title().replace("Ds462", "DS462"),
            "code_file": "research_copilot.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out / 'research_copilot.ipynb'} ({len(nb['cells'])} cells) and kernel-metadata.json ({meta['id']})")


if __name__ == "__main__":
    main()
