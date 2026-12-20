"""Interactive Gradio UI for the Research Copilot (bonus).

Run: python phase2_rag/app.py [--adapter outputs/phase3/adapter] [--share]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from phase2_rag.index import index_dir  # noqa: E402
from phase2_rag.llm import ChatLLM  # noqa: E402
from phase2_rag.pipeline import ResearchCopilot  # noqa: E402

EXAMPLES = [
    ["What new data type does QLoRA introduce and why?", "Question answering", "QLoRA-adapted", 5],
    ["Which baselines does the LoRA paper compare against on GLUE?", "Question answering", "QLoRA-adapted", 5],
    ["dense retrievers such as DPR, ColBERT and E5", "Related-work paragraph", "QLoRA-adapted", 6],
    ["What is the recommended dosage of paracetamol?", "Question answering", "Base", 5],
]


def build(index="w200", model="Qwen/Qwen2.5-1.5B-Instruct", adapter=None, llms=None):
    """llms: optional {"Base": ChatLLM, "QLoRA-adapted": ChatLLM} already loaded (reused, not reloaded)."""
    if llms is None:
        llms = {"Base": ChatLLM(model)}
        if adapter and Path(adapter).exists():
            llms["QLoRA-adapted"] = ChatLLM(model, adapter_path=adapter)
    bot = ResearchCopilot(index_dir(index), llm=llms["Base"])

    def run(query, task_label, model_choice, k):
        bot.llm = llms.get(model_choice, llms["Base"])
        task = "related_work" if task_label.startswith("Related") else "qa"
        rec = bot.ask(query, task=task, k=int(k))
        answer = re.sub(r"\[(\d{4}\.\d{4,5}), ([^\]]+)\]", r"**[\1, \2]**", rec["answer"])
        status = (f"confidence **{rec['confidence']:.3f}** (threshold {rec['threshold']:.2f})"
                  f" | routed papers: {rec['routed_papers'] or 'none'} | section intent: {rec['routed_sections'] or 'none'}"
                  + (f" | fallback: **{rec['fallback']}**" if rec["fallback"] else ""))
        evidence = [[h["rank"] + 1, f"[{h['paper_id']}, {h['section']}]", h["short"], h["section_raw"][:40],
                     h["page_start"], round(h["dense"], 3), h["text"][:300] + "..."] for h in rec["contexts"]]
        v = rec.get("verification") or {"claims": []}
        claims = [[c["claim"][:200], ", ".join(f"{p}/{s}" for p, s in c["cited"]) or "uncited",
                   "yes" if c["supported"] else "NO", round(c["cited_support"], 2), "yes" if c["conflation"] else ""]
                  for c in v["claims"]]
        return answer, status, evidence, claims

    with gr.Blocks(title="Academic Research Copilot") as demo:
        gr.Markdown("# Academic Research Copilot\nAnswers strictly from 40 arXiv papers on RAG and "
                    "parameter-efficient LLM adaptation, with [PaperID, Section] citations.")
        with gr.Row():
            q = gr.Textbox(label="Question or related-work topic", lines=2, scale=4)
            with gr.Column(scale=1):
                task = gr.Radio(["Question answering", "Related-work paragraph"], value="Question answering", label="Task")
                choice = gr.Radio(list(llms), value=list(llms)[-1], label="Generator")
                k = gr.Slider(3, 8, value=5, step=1, label="top-k")
        btn = gr.Button("Ask", variant="primary")
        ans = gr.Markdown()
        status = gr.Markdown()
        ev = gr.Dataframe(headers=["#", "citation", "paper", "section", "page", "cosine", "excerpt"], wrap=True,
                          label="Retrieved evidence")
        cl = gr.Dataframe(headers=["claim", "cites", "supported", "support", "conflation"], wrap=True,
                          label="Claim-level citation verification")
        btn.click(run, [q, task, choice, k], [ans, status, ev, cl])
        q.submit(run, [q, task, choice, k], [ans, status, ev, cl])
        gr.Examples(EXAMPLES, [q, task, choice, k])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="w200")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build(args.index, adapter=args.adapter).launch(share=args.share)
