"""goldset plugin of the icon-ranking task: search icons by their descriptions.

Standard library only (it runs inside goldset's server). The index, {icon: description text},
is `search_index.json` at the task's root, outside data/, so the server reads it but never
serves it. Icon names are never searched (CLAUDE.md hard rule 1).

    t.call("search", {q: "invest"})  ->  {"icons": [...]}   (best first, at most 60)
"""

import json
import math
import re
from array import array
from collections import Counter

TOKEN_RE = re.compile(r"[^\W_]+")
# Light English suffix stripping, so "invest" matches investment/investing/invests.
SUFFIXES = ("ments", "ment", "ings", "ing", "ies", "ed", "es", "s")


def stem(tok):
    for suf in SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3 and not tok.endswith("ss"):
            base = tok[: -len(suf)]
            return base + "y" if suf == "ies" else base
    return tok


def tokenize(text):
    return [stem(t) for t in TOKEN_RE.findall(text.casefold())]


class Search:
    """BM25 over icon descriptions, with prefix expansion for search-as-you-type.

    Postings are kept as compact arrays (term -> doc numbers and term counts), so the index
    of ~3,600 descriptions stays small in the shared container."""

    K1, B = 1.2, 0.75
    PREFIX_WEIGHT = 0.6  # a completion counts less than the word as typed

    def __init__(self, index):
        self.names = list(index)
        docs, tfs = {}, {}
        lens = array("I")
        for i, name in enumerate(self.names):
            tf = Counter(tokenize(index[name]))
            lens.append(sum(tf.values()))
            for t, f in tf.items():
                if t not in docs:
                    docs[t], tfs[t] = array("I"), array("H")
                docs[t].append(i)
                tfs[t].append(min(f, 65535))
        self.len = lens
        self.avg = sum(lens) / max(1, len(lens))
        self.docs, self.tfs = docs, tfs
        n = len(self.names)
        self.idf = {t: math.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5)) for t, d in docs.items()}
        self.vocab = sorted(self.idf)

    def _expand(self, tok, prefix):
        """Terms for one query word as (term, weight). Only the word being typed (the last
        one) is prefix-expanded."""
        terms = [(tok, 1.0)] if tok in self.idf else []
        if prefix and len(tok) >= 3:
            # Shorter completions are likelier what the user means ("invest" ->
            # "investment" over "investigation").
            terms += [(t, self.PREFIX_WEIGHT * len(tok) / len(t)) for t in self.vocab
                      if t.startswith(tok) and t != tok][:50]
        return terms

    def query(self, q, k=60):
        toks = tokenize(q)
        typing = not q[-1:].isspace()
        groups = [self._expand(t, typing and i == len(toks) - 1) for i, t in enumerate(toks)]
        groups = [g for g in groups if g]
        if not groups:
            return []
        best = [dict() for _ in groups]        # per group: doc -> best term score
        for gi, g in enumerate(groups):
            for t, w in g:
                idf = self.idf[t]
                for d, f in zip(self.docs[t], self.tfs[t]):
                    norm = self.K1 * (1 - self.B + self.B * self.len[d] / self.avg)
                    s = w * idf * f * (self.K1 + 1) / (f + norm)
                    if s > best[gi].get(d, 0.0):
                        best[gi][d] = s
        hits = set().union(*best)
        scores = []
        for d in hits:
            s = sum(b.get(d, 0.0) for b in best)
            hit_all = all(d in b for b in best)
            # Icons matching every query word rank above partial matches.
            scores.append((hit_all, s, self.names[d]))
        scores.sort(reverse=True)
        return [name for _, _, name in scores[:k]]


_cache = {"sig": None, "search": None}


def _search(ctx):
    path = ctx.task_dir / "search_index.json"
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    if _cache["sig"] != sig:
        _cache["search"] = Search(json.loads(path.read_text(encoding="utf-8")))
        _cache["sig"] = sig
    return _cache["search"]


def handle(fn, params, ctx):
    if fn == "search":
        q = str(params.get("q", ""))[:200]
        return {"icons": _search(ctx).query(q)}
    raise ValueError("unknown function: %s" % fn)
