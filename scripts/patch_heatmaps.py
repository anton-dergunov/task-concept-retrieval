#!/usr/bin/env python3
"""What late interaction looks at: the task tokens' cosines with a glyph's 16 x 16 patches, for
the GLY runs that have them (docs/reranker-plan.md §16). Mac CPU; no image tower is needed,
a run's patches.npz holds the projected patches.

    python scripts/patch_heatmaps.py stats --model GLY@sb-li     # -> results/rerank/heatmaps/stats.json
    python scripts/patch_heatmaps.py draw                        # the figures, PNG and SVG

stats: over every Realistic dev task and its 20 candidates. Does the patch term move the
ranking (its spread within a list against the pooled term's), and where do the tokens' best
patches fall (on the glyph's ink or on blank background)? It also checks that the maps add up
to the model's own score.
draw: public task text only (Realistic). The examples are not picked by hand: English tasks
in a hash order, 3 to 8 tokens, whose first-stage top icon the judge graded 3.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rerank_eval as R  # noqa: E402
from tcr import silver  # noqa: E402

OUT = R.OUT / "heatmaps"
GRID, PX = 16, 256
INK = 12                     # a patch has ink when its mean darkness (0-255) is above this
MODELS = ("GLY@sb-li", "GLY@sb-img-li", "GLY@sb-lo", "GLY@so-li")
LABEL = {"GLY@sb-li": "frozen patches\n+ pooled score", "GLY@sb-img-li": "trained patches\n+ pooled score",
         "GLY@sb-lo": "frozen patches,\nMaxSim alone"}
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def glyph(name: str) -> np.ndarray:
    """The render the image tower saw (f1_data.py's glyphs/: 256 px, centred on the ink).
    data/icons/ will not do: its glyphs sit up to 3 patches lower."""
    import io

    from PIL import Image
    from tcr.describe_v2 import glyph_png
    return np.asarray(Image.open(io.BytesIO(glyph_png(name, PX))).convert("L"), float)


def ink(name: str) -> np.ndarray:
    """(GRID, GRID) bool: which patches have ink. Row 0 is the top, as in the image tower."""
    b = PX // GRID
    return (255 - glyph(name)).reshape(GRID, b, GRID, b).mean((1, 3)) > INK


def near(m: np.ndarray) -> np.ndarray:
    """m or any of its 8 neighbours."""
    p = np.pad(m, 1)
    return np.any([p[1 + i:GRID + 1 + i, 1 + j:GRID + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)


class Maps:
    """A run's token-to-patch cosines."""

    def __init__(self, model: str):
        import torch
        self.torch, self.name = torch, model
        self.rr = R.Reranker(model, "cpu", 4)
        self.s = self.rr.scorer
        self.P = torch.nn.functional.normalize(self.s.P.float(), dim=-1)

    def __call__(self, text: str, icons: list) -> tuple:
        """(tokens, cosines (icon, token, patch), the pooled term per icon)."""
        t, s = self.torch, self.s
        ix = [self.rr.idx[n] for n in icons]
        with t.inference_mode():
            T, H, M = s.encode_full([text], False)
            C = t.einsum("ld,npd->nlp", H[0][M[0]], self.P[ix])
            pooled = s.logit_scale.exp() * (s.G[ix] @ T[0])
        ids = s.tok([text.lower() if s.lower else text], truncation=True, max_length=s.max_len)["input_ids"][0]
        toks = s.tok.convert_ids_to_tokens(ids)[:C.shape[1]]
        return toks, C.numpy(), pooled.numpy()

    def total(self, C: np.ndarray, pooled: np.ndarray) -> tuple:
        """(the patch term, the model's score)."""
        patch = float(self.s.li_scale.detach().exp()) * C.max(2).mean(1)
        return patch, (patch if self.s.li_only else patch + pooled)


def realistic() -> list:
    return [r for r in R.load_first(R.FIRST)[0] if r["dataset"] == "realistic"]


def cmd_stats(a) -> None:
    t0, m, rows = time.time(), Maps(a.model), realistic()
    cache = R.load_cache(a.model)
    inks = {}
    acc = {k: [] for k in ("patch_std", "pooled_std", "ink", "ink_share", "near", "near_share", "distinct", "gap")}
    err, spots = 0.0, np.zeros(GRID * GRID)
    for r in rows:
        _, C, pooled = m(r["parent"] or r["title"], r["top"])
        patch, total = m.total(C, pooled)
        have = cache[r["task_id"]]
        err = max(err, float(np.abs(total - [have[n] for n in r["top"]]).max()))
        acc["patch_std"].append(patch.std())
        acc["pooled_std"].append(pooled.std())
        best = C.argmax(2)
        for k, n in enumerate(r["top"]):
            if n not in inks:
                i = ink(n)
                inks[n] = (i.reshape(-1), near(i).reshape(-1))
            on, nr = inks[n]
            acc["ink"].append(on[best[k]].mean())
            acc["ink_share"].append(on.mean())
            acc["near"].append(nr[best[k]].mean())
            acc["near_share"].append(nr.mean())
            acc["distinct"].append(len(set(best[k])) / len(best[k]))
        acc["gap"].append((C.max(2) - C.mean(2)).mean())
        np.add.at(spots, best.reshape(-1), 1)
    med = lambda k: round(float(np.median(acc[k])), 4)  # noqa: E731
    mean = lambda k: round(float(np.mean(acc[k])), 3)   # noqa: E731
    rec = {"model": a.model, "tasks": len(rows), "pairs": len(rows) * R.K,
           "patch_term_std_in_list": med("patch_std"),
           "pooled_term_std_in_list": None if m.s.li_only else med("pooled_std"),
           "best_patch_on_ink": mean("ink"), "patches_with_ink": mean("ink_share"),
           "best_patch_on_or_beside_ink": mean("near"), "patches_on_or_beside_ink": mean("near_share"),
           "distinct_best_patches_per_token": mean("distinct"), "max_minus_mean_cosine": mean("gap"),
           "top5_positions_share": round(float(np.sort(spots)[::-1][:5].sum() / spots.sum()), 3),
           "max_abs_diff_to_cached_scores": round(err, 5)}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "stats.json"
    with open(OUT / ".stats.lock", "w") as lock:       # several models may finish at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.model] = rec
        p.write_text(json.dumps({k: d[k] for k in MODELS if k in d}, indent=1) + "\n")
    (OUT / ".stats.lock").unlink(missing_ok=True)
    print(json.dumps(rec, indent=1), f"\n{time.time() - t0:.0f} s", file=sys.stderr)


def examples(m: Maps, n: int) -> list:
    """The first n Realistic tasks in a hash order that pass the rule in the module's docstring."""
    from tcr.datasets import load
    lang = {t["id"]: t.get("lang", "en") for t in load("realistic")}
    golds = silver.with_extra({"realistic": silver.eval_gold("realistic")}, list(R.EXTRA))["realistic"]
    out, seen = [], set()
    for r in sorted(realistic(), key=lambda r: hashlib.sha1(f"heat:{r['task_id']}".encode()).hexdigest()):
        text, icon = r["parent"] or r["title"], r["top"][0]
        k = len(m.s.tok([text.lower()])["input_ids"][0]) - 1          # without the end token
        g = golds[r["task_id"]].grades.get(silver.canonical(icon), 0)
        if lang.get(r["task_id"]) == "en" and 3 <= k <= 8 and g == 3 and icon not in seen:
            seen.add(icon)
            out.append((text, icon))
        if len(out) == n:
            break
    return out


def show(tok: str) -> str:
    return "end token" if tok == "<eos>" else tok.replace("▁", "")


def figure(rows: list, path: Path, label) -> None:
    """rows: (label, icon, tokens, cosines (token, patch)). One colour scale for the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    ncol = 1 + max(len(r[2]) for r in rows)
    lo, hi = min(r[3].min() for r in rows), max(r[3].max() for r in rows)
    w, h, left = 1.12, 1.42, 1.75
    fig, axes = plt.subplots(len(rows), ncol, figsize=(left + w * ncol, h * len(rows) + 0.75), squeeze=False)
    fig.subplots_adjust(left=left / (left + w * ncol), right=0.995, top=1 - 0.3 / (h * len(rows) + 0.75),
                        bottom=0.72 / (h * len(rows) + 0.75), wspace=0.08, hspace=0.3)
    im = None
    for i, (lab, icon, toks, C) in enumerate(rows):
        g = glyph(icon)
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d5d5d2")
                s.set_linewidth(0.6)
            if j == 0:
                ax.imshow(g, cmap="gray", vmin=0, vmax=255, extent=(0, GRID, GRID, 0), interpolation="antialiased")
                ax.set_title("glyph" if i == 0 else "", fontsize=9, color="#52514e", pad=4)
                ax.text(-0.12, 0.5, label(lab), transform=ax.transAxes, ha="right", va="center", fontsize=9,
                        color="#0b0b0b", linespacing=1.3)
            elif j <= len(toks):
                c = C[j - 1].reshape(GRID, GRID)
                im = ax.imshow(c, cmap=cmap, vmin=lo, vmax=hi, extent=(0, GRID, GRID, 0), interpolation="nearest")
                x = (np.arange(PX) + 0.5) * GRID / PX
                ax.contour(x, x, g, levels=[128], colors="#0b0b0b", linewidths=0.6)
                y0, x0 = np.unravel_index(int(c.argmax()), c.shape)
                ax.plot(x0 + 0.5, y0 + 0.5, "o", ms=6.5, mfc="#f18a59", mec="white", mew=1.1, clip_on=False, zorder=5)
                ax.set_xlim(0, GRID)
                ax.set_ylim(GRID, 0)
                ax.set_title(show(toks[j - 1]), fontsize=9, color="#0b0b0b", pad=4,
                             style="italic" if toks[j - 1] == "<eos>" else "normal")
            else:
                ax.axis("off")
    H = h * len(rows) + 0.75
    cax = fig.add_axes([left / (left + w * ncol), 0.36 / H, 0.22, 0.11 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0, colors="#52514e")
    fig.text(left / (left + w * ncol) + 0.24, 0.40 / H, "cosine of the token with each patch", fontsize=8.5,
             color="#52514e", va="center")
    mx = left / (left + w * ncol) + 0.24 + 2.45 / (left + w * ncol)
    fig.add_artist(plt.Line2D([mx], [0.41 / H], marker="o", ms=6.5, mfc="#f18a59", mec="white", mew=1.1, ls=""))
    fig.text(mx + 0.12 / (left + w * ncol), 0.40 / H, "best patch: all that MaxSim keeps", fontsize=8.5,
             color="#52514e", va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor="white")
    plt.close(fig)
    print(f"-> {path}.png / .svg", file=sys.stderr)


def cmd_draw(a) -> None:
    import textwrap
    m = Maps("GLY@sb-li")
    ex = examples(m, a.n)
    print("examples: " + "; ".join(f"{t} -> {i}" for t, i in ex), file=sys.stderr)

    def row(mm, lab, text, icon):
        toks, C, _ = mm(text, [icon])
        return lab, icon, toks, C[0]

    figure([row(m, t, t, i) for t, i in ex], OUT / "sb-li-examples",
           lambda s: "\n".join(textwrap.wrap(s, 22)))
    text, icon = ex[a.which]
    rows = [row(m, "GLY@sb-li", text, icon)]
    del m
    for name in ("GLY@sb-img-li", "GLY@sb-lo"):
        rows.append(row(Maps(name), name, text, icon))
    figure(rows, OUT / "three-models", LABEL.get)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stats", "draw"])
    ap.add_argument("--model", default="GLY@sb-li", choices=MODELS)
    ap.add_argument("--n", type=int, default=4, help="draw: example tasks")
    ap.add_argument("--which", type=int, default=0, help="draw: the example compared across models")
    a = ap.parse_args()
    {"stats": cmd_stats, "draw": cmd_draw}[a.cmd](a)


if __name__ == "__main__":
    main()
