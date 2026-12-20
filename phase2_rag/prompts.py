"""Prompt templates for grounded, citation-enforced generation.

The SAME build_messages() is used at inference (Phase 2) and to format the fine-tuning
data (Phase 3), so the LoRA adapter is trained on exactly the prompt it will see.

Citation format (Track 1): [PaperID, Section]  e.g.  [2106.09685, Method]
"""
import re

FALLBACK = "Insufficient evidence: the retrieved papers do not answer this question."

SYSTEM_PROMPT = (
    "You are a research copilot that answers questions about arXiv papers.\n"
    "Use ONLY the context excerpts given by the user. Never use outside knowledge.\n"
    "Citation rules:\n"
    "- End every sentence with at least one citation copied exactly from an excerpt header, "
    "in the form [PaperID, Section], for example [2106.09685, Method].\n"
    "- Cite only excerpts that support the sentence. Never invent paper IDs, sections or numbers.\n"
    f"If the excerpts do not contain the answer, reply exactly: {FALLBACK}"
)

TASKS = {
    "qa": "Question: {query}\nAnswer in 1-4 sentences and cite every sentence.",
    "related_work": ("Task: write one related-work paragraph (4-6 sentences) about: {query}\n"
                     "Compare the approaches of the different papers and cite every sentence."),
}
# Repeated at the END of the user turn: small models follow the most recent instruction best.
FORMAT_REMINDER = ("Format: put the tag of the supporting excerpt at the end of EVERY sentence, before the "
                   "full stop, copied exactly from the excerpt header (for example {example}). "
                   "If the excerpts do not answer it, reply exactly: " + FALLBACK)

REFUSAL_PATTERNS = re.compile(
    r"insufficient evidence|(do|does|did) not (contain|provide|mention|include|discuss|specify)|"
    r"(not|no) (information|evidence) (is |was )?(provided|available|given)|cannot be answered|"
    r"not (mentioned|provided|available|stated) in the (context|excerpts|papers)|unable to answer", re.I)


def citation_tag(chunk) -> str:
    return f"[{chunk['paper_id']}, {chunk['section']}]"


def format_context(chunks) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"Excerpt {i} {citation_tag(c)}\n"
                      f"Paper: {c['title']} ({c['short']}, {c['year']}) | {c['section_raw']}\n"
                      f"{c['text']}")
    return "\n\n".join(blocks)


def build_messages(query, chunks, task="qa"):
    example = citation_tag(chunks[0]) if chunks else "[2106.09685, Method]"
    user = (f"Context excerpts:\n\n{format_context(chunks)}\n\n{TASKS[task].format(query=query)}\n"
            f"{FORMAT_REMINDER.format(example=example)}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def is_refusal(text: str) -> bool:
    head = text.strip()[:250]
    return bool(REFUSAL_PATTERNS.search(head)) and len(text.split()) < 60
