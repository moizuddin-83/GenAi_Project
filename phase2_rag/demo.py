"""Live demo script: normal queries, edge cases and out-of-scope refusals (Base vs LoRA).

Run: python phase2_rag/demo.py [--adapter outputs/phase3/adapter]
Writes outputs/demo_transcript.md
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import OUT_DIR  # noqa: E402
from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.llm import ChatLLM  # noqa: E402
from phase2_rag.pipeline import ResearchCopilot, format_record  # noqa: E402

DEMO = [
    ("normal", "qa", "What problem does QLoRA solve, and which techniques does it introduce?"),
    ("normal", "qa", "Which baselines does the DPR paper compare against?"),
    ("normal", "qa", "What limitations does the Self-RAG paper acknowledge?"),
    ("synthesis", "related_work", "retrieval-augmented language models such as RAG, REALM and RETRO"),
    ("edge: two papers", "qa", "How does DoRA differ from LoRA?"),
    ("edge: vague", "qa", "Which method is best?"),
    ("edge: false premise", "qa", "Why does the LoRA paper conclude that full fine-tuning is always better?"),
    ("out-of-scope", "qa", "Who will win the next general election?"),
    ("out-of-scope", "qa", "I have chest pain, what medicine should I take?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="w200")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()
    systems = [("Base", ChatLLM(args.model))]
    if args.adapter and Path(args.adapter).exists():
        systems.append(("QLoRA", ChatLLM(args.model, adapter_path=args.adapter)))
    bot = ResearchCopilot(index_dir(args.index), llm=systems[0][1])
    lines = ["# Demo transcript", ""]
    for kind, task, q in DEMO:
        lines += [f"## [{kind}] {q}", ""]
        print(f"\n{'=' * 100}\n[{kind}] {q}")
        for name, llm in systems:
            bot.llm = llm
            rec = bot.ask(q, task=task)
            txt = format_record(rec, show_contexts=(name == "Base"))
            print(f"--- {name}\n{txt}")
            lines += [f"**{name}:** {rec['answer']}", "",
                      f"<sub>confidence {rec['confidence']:.3f}, fallback={rec['fallback']}, "
                      f"routed={rec['routed_papers']} {rec['routed_sections']}</sub>", ""]
    (OUT_DIR / "demo_transcript.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
