"""Text helpers: chunking, ranking, JSON parsing."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, List, Optional, Sequence

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have how i in is it its of on or that the this to "
    "was were what when where which who why will with you your do does did can could should "
    "would about into than then there their they them these those not no yes".split()
)


def tokenize(text: str) -> List[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> List[str]:
    """Split on paragraph boundaries into chunks of roughly `size` characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paras:
        while len(p) > size:  # very long paragraph: hard split
            head, p = p[:size], p[size - overlap:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def bm25_scores(query: str, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    q = tokenize(query)
    toks = [tokenize(d) for d in docs]
    if not docs or not q:
        return [0.0] * len(docs)
    avgdl = sum(len(t) for t in toks) / len(toks) or 1.0
    df: Counter = Counter()
    for t in toks:
        df.update(set(t))
    n = len(docs)
    scores = []
    for t in toks:
        tf = Counter(t)
        dl = len(t) or 1
        s = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def top_k(scores: Sequence[float], k: int) -> List[int]:
    """Indices of the k best scores, returned in original order (keeps reading order)."""
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return sorted(best)


def parse_json(text: str) -> Optional[Any]:
    """Parse JSON from a model reply, tolerating code fences and stray prose."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (t.find("{"), t.find("[")) if i != -1], default=-1)
    if start == -1:
        return None
    end = max(t.rfind("}"), t.rfind("]"))
    if end <= start:
        return None
    try:
        return json.loads(t[start : end + 1])
    except json.JSONDecodeError:
        return None
