"""Text-overlap metrics implemented from scratch (no external packages).

ROUGE-L uses the longest common subsequence (LCS) between token sequences:
    P = LCS / len(pred), R = LCS / len(ref), F1 = 2PR / (P + R)
"""
import re

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str):
    return _TOKEN.findall(text.lower())


def lcs_length(a, b) -> int:
    """Classic O(len(a) * len(b)) dynamic programme with two rolling rows."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    lcs = lcs_length(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def rouge_l_multi(pred: str, refs) -> float:
    """Max ROUGE-L over several references (SciTLDR has multiple TL;DRs per paper)."""
    return max((rouge_l(pred, r) for r in refs), default=0.0)
