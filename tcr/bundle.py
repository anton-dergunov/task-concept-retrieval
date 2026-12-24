"""Deployable matcher bundles: export a method as standalone files, and score with one.

The agenda (agentic-org-planner) runs a matcher without this repository, without
torch and without sentence-transformers: only onnxruntime + tokenizers + numpy.
A *bundle* is everything that runner needs, precomputed here:

  manifest.json  what the files are, how to build the query text, gate/fusion
                 settings, and where to download the ONNX encoder (URL + sha256)
  names.txt      icon names, one per line; row i of every matrix is icon i
  dense.npy      fused dense matrix D (fp16). M1's score
                   sum_f w_f * cos(q, e_f) / sum_f w_f
                 is linear in the normalized query q, so it collapses to D @ q
  prior.npy      additive quality prior (QUALITY_PRIOR_WEIGHT * usefulness)
  bm25.npz       B1 as a sparse vocab x icons weight matrix (CSR). Okapi BM25's
                 per-(term, icon) weight does not depend on the query, so a
                 query's raw score is the sum of the rows of its tokens

Formats 2 and 3 add a second stage over the first one's top k: icon descriptions for a
cross-encoder (docs.jsonl) or glyph vectors for a text tower (glyph.npy); see their sections.

The icon side is encoded with the *same* ONNX encoder the runner uses, so both
sides share one vector space. `BundleMatcher` scores through the same
`HybridMatcher` code as M3, so the deployed artifact can be compared with M3
directly (`scripts/export_bundle.py --check`).

The runner in agentic-org-planner (`scripts/org_task_icon_matcher.py`) mirrors
`OnnxEncoder`, `compose_query` and the scoring here; keep them in step.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config
from .data import IconDoc
from .methods.base import Matcher
from .methods.bm25 import BM25Matcher, _tokenize
from .methods.hybrid import HybridMatcher
from .org_query import normalize_text

BUNDLE_FORMAT = 1

# The encoder the bundle is built for: multilingual-e5-small (MIT), exported to
# ONNX by Xenova. Pinned to a revision; files verified by sha256.
#
# fp16, not the int8 export: on the Realistic tasks the bundle agrees with M3 on
# 99.8% of top-1 picks with the fp16 (and fp32) encoder, but on only 80% with
# int8. e5 packs icon scores tightly (median top-1/top-2 margin 0.003), and int8
# noise (query cosine 0.996 to fp32) is enough to reorder those near-ties. fp16
# costs 235 MB against int8's 118 MB and fp32's 470 MB.
_HF = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
ENCODER = {
    "name": "intfloat/multilingual-e5-small (Xenova ONNX, fp16)",
    "model": {
        "url": f"{_HF}/onnx/model_fp16.onnx",
        "sha256": "0e0fe349c99ea21c6f3aa273af21f7fb753c1e1174ef1647032029c2be3251c3",
        "size": 235336732,
    },
    "tokenizer": {
        "url": f"{_HF}/tokenizer.json",
        "sha256": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        "size": 17082730,
    },
    "query_prefix": "query: ",
    "doc_prefix": "passage: ",
    "max_length": 512,
}

# BM25 parameters: rank_bm25.BM25Okapi defaults, and B1's saturation constant.
BM25_K1, BM25_B, BM25_EPSILON = 1.5, 0.75, 0.25
TOKEN_PATTERN = r"[^\W_]+"   # must equal methods/bm25.py's _TOKEN_RE


# --- Encoder ------------------------------------------------------------------

def fetch(spec: dict, cache_dir: Path) -> Path:
    """Return the local copy of SPEC ({url, sha256}), downloading it once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{spec['sha256'][:16]}-{spec['url'].rsplit('/', 1)[-1]}"
    if path.exists() and _sha256(path) == spec["sha256"]:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"downloading {spec['url']} ...", flush=True)
    urllib.request.urlretrieve(spec["url"], tmp)
    got = _sha256(tmp)
    if got != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {spec['url']}: {got}")
    tmp.replace(path)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxEncoder:
    """Sentence encoder: tokenizer -> ONNX transformer -> mean pool -> L2."""

    def __init__(self, spec: dict = ENCODER, cache_dir: Optional[Path] = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cache_dir = cache_dir or (config.CACHE_DIR / "onnx")
        self.spec = spec
        self.tokenizer = Tokenizer.from_file(str(fetch(spec["tokenizer"], cache_dir)))
        self.tokenizer.enable_truncation(spec["max_length"])
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # Basic graph optimizations only: onnxruntime 1.27's layer-norm fusion
        # fails to load the fp16 encoder (fixed by 1.30), and the exporter and
        # the runner must run the same graph to give the same answers.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(str(fetch(spec["model"], cache_dir)), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: Sequence[str], prefix: str = "") -> np.ndarray:
        """One L2-normalized vector per text.

        Texts are run one at a time, never batched, so a text's vector cannot
        depend on its batch mates. With an int8 export it would: activations are
        quantized with a scale taken over the whole input tensor (measured: cosine
        0.996 to itself, as large as the int8-vs-fp32 difference)."""
        out = []
        for t in texts:
            enc = self.tokenizer.encode(prefix + t)
            ids = np.array([enc.ids], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            pooled = self.session.run(None, feeds)[0][0].mean(axis=0)   # (seq, dim) -> (dim,)
            out.append(pooled / max(float(np.linalg.norm(pooled)), 1e-12))
        return np.array(out, dtype=np.float32)


# --- Query text -----------------------------------------------------------------

_STATS_COOKIE_RE = re.compile(r"\s*\[\d*(?:/\d*|%)\]")


def normalize(text: str, mode: str) -> str:
    """The named normalizations a manifest may ask for.

    "org-plain": drop statistics cookies ([1/3], [50%]), then `normalize_text`
    (links -> readable text, emphasis markers, timestamps, planning keywords).
    "none": the text as is, org markup included.
    """
    if mode == "none":
        return text.strip()
    if mode == "org-plain":
        return normalize_text(_STATS_COOKIE_RE.sub("", text))
    raise ValueError(f"unknown normalization {mode!r}")


def compose_query(task: dict, query_spec: dict) -> str:
    """Build the matcher's query text from a task record, per the manifest.

    Same shape as `org_tasks.query_text`: the title, prefixed by the nearest parent
    heading when "parents" is an input, followed by a body prefix when "body" is.
    """
    inputs, mode = query_spec["inputs"], query_spec["normalize"]
    text = normalize(task.get("title") or "", mode)
    parents = task.get("parents") or []
    if "parents" in inputs and parents:
        parent = normalize(parents[-1], mode)
        text = f"{parent}: {text}" if parent else text
    body = task.get("body") or ""
    if "body" in inputs and body:
        body = normalize(body.replace("\n", " "), mode)[:query_spec["body_chars"]]
        text = f"{text}. {body}" if text else body
    return text


# --- Export ---------------------------------------------------------------------

def bm25_weights(docs: Sequence[List[str]]) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """rank_bm25.BM25Okapi as a CSR matrix: (vocab, indptr, indices, data).

    Row t holds weight(t, d) = idf(t) * tf(k1+1) / (tf + k1(1 - b + b*dl/avgdl))
    for every icon d containing t, so get_scores(query) == sum of the query's rows
    (a token repeated in the query counts once per occurrence, as in rank_bm25).
    """
    n = len(docs)
    freqs = [Counter(d) for d in docs]
    doc_len = np.array([len(d) for d in docs], dtype=np.float64)
    avgdl = doc_len.sum() / n
    df = Counter(t for f in freqs for t in f)
    idf = {t: np.log(n - c + 0.5) - np.log(c + 0.5) for t, c in df.items()}
    eps = BM25_EPSILON * (sum(idf.values()) / len(idf))
    idf = {t: (eps if v < 0 else v) for t, v in idf.items()}

    vocab = sorted(df)
    rows: Dict[str, List[Tuple[int, float]]] = {t: [] for t in vocab}
    norm = BM25_K1 * (1 - BM25_B + BM25_B * doc_len / avgdl)
    for d, f in enumerate(freqs):
        for t, tf in f.items():
            rows[t].append((d, idf[t] * tf * (BM25_K1 + 1) / (tf + norm[d])))
    indptr, indices, data = [0], [], []
    for t in vocab:
        for d, w in rows[t]:
            indices.append(d)
            data.append(w)
        indptr.append(len(indices))
    return (vocab, np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32),
            np.array(data, dtype=np.float32))


def fused_dense(icons: Sequence[IconDoc], encoder: OnnxEncoder,
                field_weights: Dict[str, float]) -> np.ndarray:
    """D = sum_f (w_f / sum w) * E_f, each E_f the row-normalized field embeddings."""
    total = sum(field_weights.values())
    dense = None
    for f, w in field_weights.items():
        emb = encoder.encode([ic.field_text(f) for ic in icons], prefix=encoder.spec["doc_prefix"])
        dense = emb * (w / total) if dense is None else dense + emb * (w / total)
    return dense


def _tag(out_dir: Path, files: Sequence[str], manifest: dict, method: str) -> str:
    """Cache identity: a consumer that caches answers drops them when this changes.
    It covers everything that decides an answer: the matrices and every setting
    (encoder, query, fusion), but not `source`, which changes with every commit, nor
    the model files' URLs: their sha256 already names them, so moving a file (e.g.
    pinning a Hugging Face revision) keeps the agenda's cached icons. A format-1 `gate`
    is a record of how fusion.threshold was set; format 2's holds the threshold itself
    (its record is `gate_fit`)."""
    skip = {"source", "gate_fit"} | ({"gate"} if manifest.get("format", 1) == 1 else set())

    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k != "url"}
        return v
    digest = hashlib.sha256()
    for f in files:
        digest.update((out_dir / f).read_bytes())
    digest.update(json.dumps({k: (strip(v) if k in ("encoder", "rerank") else v)
                              for k, v in manifest.items() if k not in skip},
                             sort_keys=True).encode())
    return f"{method}-{digest.hexdigest()[:12]}"


def export(out_dir: Path, icons: Sequence[IconDoc], encoder: OnnxEncoder,
           method: str = "M3", source: str = "") -> dict:
    """Write a bundle for METHOD (M3: B1 + M1 fused by RRF; M1: dense only)."""
    if method not in ("M1", "M3"):
        raise ValueError("only M1 and M3 can be bundled")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [ic.name for ic in icons]
    version = icons[0].version if icons else config.DESC_VERSION
    dense = fused_dense(icons, encoder, config.field_weights(version)).astype(np.float16)
    prior = (config.QUALITY_PRIOR_WEIGHT *
             np.array([ic.usefulness for ic in icons], dtype=np.float32))
    (out_dir / "names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    np.save(out_dir / "dense.npy", dense)
    np.save(out_dir / "prior.npy", prior)
    files = ["names.txt", "dense.npy", "prior.npy"]
    if method == "M3":
        vocab, indptr, indices, data = bm25_weights(
            [_tokenize(ic.document(include_examples=True)) for ic in icons])
        np.savez_compressed(out_dir / "bm25.npz", vocab=np.array(vocab), indptr=indptr,
                            indices=indices, data=data)
        files.append("bm25.npz")
    elif (out_dir / "bm25.npz").exists():
        (out_dir / "bm25.npz").unlink()

    manifest = {
        "format": BUNDLE_FORMAT,
        "method": method,
        "source": source,
        "descriptions": version,
        "icons": "names.txt",
        "encoder": {k: v for k, v in encoder.spec.items() if k != "doc_prefix"},
        "query": {"inputs": ["title"], "normalize": "org-plain", "body_chars": 400},
        "dense": {"matrix": "dense.npy", "prior": "prior.npy"},
        "bm25": ({"matrix": "bm25.npz", "token_pattern": TOKEN_PATTERN,
                  "saturation": BM25Matcher.SAT_K} if method == "M3" else None),
        "fusion": {"rrf_k": config.RRF_K, "pool": 50, "threshold": config.ABSTAIN_THRESHOLD},
    }
    manifest = {"tag": _tag(out_dir, files, manifest, method), **manifest}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --- F1: a fine-tuned dual encoder (tcr/finetune.py) ------------------------------
#
# The checkpoint's transformer is exported to ONNX with `last_hidden_state` as its
# output, the same interface as the Xenova export above: the runner tokenizes, mean
# pools and L2-normalizes, exactly as train_f1.py does. The icon side is the matrix
# FineTunedMatcher scores with (PyTorch fp32, mostly computed on Kaggle's GPU); the
# export check measures how often the ONNX query side agrees with it.

F1_PRECISIONS = ("fp16", "fp32", "int8")
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/{revision}/{file}"


def _file_spec(path: Path, url: str) -> dict:
    return {"url": url, "sha256": _sha256(path), "size": path.stat().st_size}


def export_f1_onnx(model_path: Path, out_dir: Path, precision: str = "fp16",
                   hf_repo: str = "", revision: str = "main") -> dict:
    """Export F1 checkpoint MODEL_PATH as `model_<precision>.onnx` + `tokenizer.json`
    in OUT_DIR (the folder that is uploaded to Hugging Face as HF_REPO). Returns the
    manifest's encoder spec. An existing ONNX file is reused, not rebuilt.

    fp16 is traced from the fp16 model; fp32 and int8 export fp32 first (with external
    data: e5-large's fp32 weights are over protobuf's 2 GB), then convert
    (`_onnx_at_precision`)."""
    if precision not in F1_PRECISIONS:
        raise ValueError(f"precision must be one of {F1_PRECISIONS}")
    meta = json.loads((model_path / "f1_meta.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"model_{precision}.onnx"
    if precision == "fp16":
        # Traced in fp16 directly: the fp32 trace of e5-large passes the 6 GB a job may
        # use on the Mac (memguard); fp16 holds half the weights and needs no conversion.
        if not target.exists():
            part = target.with_suffix(".part")
            _torch_to_onnx(model_path, part, half=True)
            _to_fp16(part, part)
            part.replace(target)
    else:
        _onnx_at_precision(lambda fp32: _torch_to_onnx(model_path, fp32), out_dir, target, precision)
    # The checkpoint's tokenizer.json keeps training's padding (to a multiple of 8). The
    # runner feeds every id with attention mask 1, so pads would be mean-pooled into the
    # vector (top-1 agreement with PyTorch fell to 78%). Shipped with padding and
    # truncation off; the runner sets truncation from the manifest. Edited as JSON, not
    # re-saved by `tokenizers`, whose output is not byte-stable (the sha256 would change
    # with every export, and with it the bundle's tag).
    tok = json.loads((model_path / "tokenizer.json").read_text(encoding="utf-8"))
    tok["padding"] = tok["truncation"] = None
    (out_dir / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")

    def url(name: str) -> str:
        return HF_RESOLVE.format(repo=hf_repo, revision=revision, file=name) if hf_repo else ""
    return {
        "name": f"{meta['run']} (fine-tuned {meta['base_model']}, ONNX {precision})",
        "model": _file_spec(target, url(target.name)),
        "tokenizer": _file_spec(out_dir / "tokenizer.json", url("tokenizer.json")),
        "query_prefix": meta["query_prefix"],
        "max_length": meta["max_query_len"],
    }


def _onnx_at_precision(build_fp32, out_dir: Path, target: Path, precision: str) -> None:
    """TARGET as ONNX at PRECISION, unless it exists: BUILD_FP32(path) writes the fp32
    graph (to a temporary folder in OUT_DIR), then it is converted: fp16 with
    onnxruntime's converter (inputs and outputs stay fp32), int8 with dynamic
    quantization. Each step runs on its own, so only one copy of the weights is in
    memory at a time."""
    import shutil

    if target.exists():
        return
    tmp = out_dir / ".fp32"
    fp32 = tmp / "model.onnx"
    if not fp32.exists():
        build_fp32(fp32)
    if precision == "fp32":
        if any(tmp.glob("*.data")) or fp32.stat().st_size > 2_000_000_000:
            raise ValueError("fp32 needs external data for this model; the runner "
                             "loads one file, so use fp16")
        shutil.move(str(fp32), target)
    elif precision == "fp16":
        _to_fp16(fp32, target.with_suffix(".part"))
        target.with_suffix(".part").replace(target)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(target.with_suffix(".part")),
                         weight_type=QuantType.QInt8)
        target.with_suffix(".part").replace(target)
    shutil.rmtree(tmp, ignore_errors=True)


def _to_fp16(src: Path, dst: Path) -> None:
    """onnxruntime's fp16 converter on the graph in SRC (inputs and outputs stay fp32).
    The fp16 trace is not fp16 throughout: its constant folding stores the transposed
    Linear weights as fp32, and the layers after them compute in fp32 (1.7 GB for
    e5-large). The converter makes every float tensor and Cast fp16, as for an fp32
    trace. Shape inference runs on the file: in memory it serializes the model, which
    fails past protobuf's 2 GB."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    shaped = dst.with_name(dst.name + ".shaped")
    onnx.shape_inference.infer_shapes_path(str(src), str(shaped))
    model = onnx.load(str(shaped))
    shaped.unlink()
    model = convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)
    onnx.save(model, str(dst))

def _torch_to_onnx(model_path: Path, out: Path, half: bool = False) -> None:
    """The checkpoint's transformer as ONNX: (input_ids, attention_mask) ->
    last_hidden_state (float32), dynamic batch and sequence axes. HALF: fp16 weights and
    activations (traced from the fp16 model; the output is cast back to fp32)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    class _Hidden(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()

    tok = AutoTokenizer.from_pretrained(model_path)
    model = _Hidden(AutoModel.from_pretrained(
        model_path, dtype=torch.float16 if half else torch.float32).eval())
    enc = tok(["query: book a dentist appointment"], return_tensors="pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"]), str(out),
            input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "attention_mask": {0: "batch", 1: "seq"},
                          "last_hidden_state": {0: "batch", 1: "seq"}},
            opset_version=17, dynamo=False)


def export_f1(out_dir: Path, names: Sequence[str], matrix: np.ndarray, encoder_spec: dict,
              threshold: float, gate: dict, source: str = "") -> dict:
    """Write a dense-only bundle for an F1 run: the icon matrix (fp16), a zero prior
    (F1 has none), the title with its nearest parent as the query, and the gate's
    z-threshold. `gate` records how the threshold was set (not part of the tag)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    np.save(out_dir / "dense.npy", np.asarray(matrix, dtype=np.float16))
    np.save(out_dir / "prior.npy", np.zeros(len(names), dtype=np.float32))
    if (out_dir / "bm25.npz").exists():
        (out_dir / "bm25.npz").unlink()
    files = ["names.txt", "dense.npy", "prior.npy"]
    manifest = {
        "format": BUNDLE_FORMAT,
        "method": "F1",
        "source": source,
        "descriptions": "v2",
        "icons": "names.txt",
        "encoder": encoder_spec,
        "query": {"inputs": ["title", "parents"], "normalize": "org-plain", "body_chars": 400},
        "dense": {"matrix": "dense.npy", "prior": "prior.npy"},
        "bm25": None,
        "fusion": {"rrf_k": config.RRF_K, "pool": 50, "threshold": round(float(threshold), 4)},
        "gate": gate,
    }
    manifest = {"tag": _tag(out_dir, files, manifest, "F1"), **manifest}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def place_in_cache(spec: dict, path: Path, cache_dir: Path) -> Path:
    """Put PATH where `fetch` (and the agenda runner's fetch) looks for SPEC, as a hard
    link when possible, so neither downloads a file that is not uploaded yet."""
    import os
    import shutil
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = spec["url"].rsplit("/", 1)[-1] if spec.get("url") else path.name
    dest = cache_dir / f"{spec['sha256'][:16]}-{name}"
    if not dest.exists():
        try:
            os.link(path, dest)
        except OSError:
            shutil.copyfile(path, dest)
    return dest


# --- Format 2: two query views fused by max, then a cross-encoder over the top k ----
#
# docs/deployment.md "Format 2". The first stage scores every icon with the title view
# and the parent view ("parent: title"; the title view when there is no parent) and
# keeps the elementwise max. A cross-encoder scores (query, icon document) for its top
# k, the query being the parent view; the shown order is
#     w * z(cross-encoder) + (1 - w) * z(first stage),   z within the k,
# and the gate reads one signal (manifest gate.signal): the first stage's (max - mean)
# / std over all icons ("first_z"; the cross-encoder then runs only when the gate
# shows an icon), the blended top-1 ("blend_z") or the cross-encoder's top logit
# ("ce_top"). scripts/rerank_eval.py `deploy` fits w and the gate.

BLEND_FORMAT = 2

# --- Format 3: the same, with a glyph tower as the second stage -----------------------
#
# docs/deployment.md "Format 3". Everything but the second stage is format 2's. Here one
# text vector is compared with a fixed vector per glyph (`glyph.npy`), so a task costs one
# short text instead of k (query, document) pairs. The tower is SigLIP 2's: its text is
# lowercased, padded to exactly `pad_to` tokens, and it takes no attention mask, the
# opposite of the e5 encoder's rule. Its vector is L2-normalized outside the graph.

GLYPH_FORMAT = 3


def _ce_to_onnx(model_path: Path, out: Path) -> list:
    """A sequence-classification checkpoint as fp32 ONNX: (input_ids, attention_mask
    [, token_type_ids]) -> logits (batch, 1), dynamic batch and sequence axes."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in tok.model_input_names]

    class _Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *xs):
            return self.m(**dict(zip(names, xs))).logits

    model = _Logits(AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=1, torch_dtype=torch.float32).eval())
    enc = tok(["book a dentist appointment"] * 2, ["a tooth", "a basket of groceries to buy"],
              padding=True, return_tensors="pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    axes = {n: {0: "batch", 1: "seq"} for n in names}
    with torch.inference_mode():
        torch.onnx.export(model, tuple(enc[n] for n in names), str(out), input_names=names,
                          output_names=["logits"], dynamic_axes={**axes, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
    return names


def export_ce_onnx(model_path: Path, out_dir: Path, precision: str = "fp16", hf_repo: str = "",
                   revision: str = "main", max_length: int = 256) -> dict:
    """Export cross-encoder MODEL_PATH (a round 7 RR@ run) as `model_<precision>.onnx` +
    `tokenizer.json` in OUT_DIR (the folder uploaded to Hugging Face as HF_REPO). Returns
    the manifest's rerank model spec (without the bundle's own settings). The tokenizer
    ships with truncation and padding off, as the encoder's does; the runner sets pair
    truncation (only the document is cut, to MAX_LENGTH tokens in all) and pads within
    a task's batch, as training's tokenizer call did."""
    if precision not in F1_PRECISIONS:
        raise ValueError(f"precision must be one of {F1_PRECISIONS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"model_{precision}.onnx"
    _onnx_at_precision(lambda fp32: _ce_to_onnx(model_path, fp32), out_dir, target, precision)
    tok = json.loads((model_path / "tokenizer.json").read_text(encoding="utf-8"))
    pad = (tok.get("padding") or {}).get("pad_token") or "<pad>"
    tok["padding"] = tok["truncation"] = None
    (out_dir / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    meta = json.loads((model_path / "rr_meta.json").read_text())

    def url(name: str) -> str:
        return HF_RESOLVE.format(repo=hf_repo, revision=revision, file=name) if hf_repo else ""
    return {
        "name": f"{meta['run']} (fine-tuned {meta['base_model']}, ONNX {precision})",
        "model": _file_spec(target, url(target.name)),
        "tokenizer": _file_spec(out_dir / "tokenizer.json", url("tokenizer.json")),
        "max_length": max_length,
        "truncation": "only_second",
        "pad_token": pad,
    }


def _lookup_from_input(path: Path) -> None:
    """Make the token lookup of the graph in PATH read `input_ids` itself, not SigLIP's
    reshaped copy of it (the same ids: the input is already [batch, length]). onnxruntime
    runs an fp16 node on the CPU in fp32 when its input comes from another node: the lookup
    then cast the whole 256,000-token table to fp32 on every call (2.5 GB and ~3x the time)."""
    import onnx
    model = onnx.load(str(path))
    table = max(model.graph.initializer, key=lambda t: len(t.raw_data)).name
    lookups = [n for n in model.graph.node if table in n.input]
    if [n.op_type for n in lookups] != ["Gather"]:
        raise ValueError(f"{path}: expected one Gather on the token table {table}")
    lookups[0].input[1] = "input_ids"
    onnx.save(model, str(path))


def export_glyph_onnx(tower, model_path: Path, out_dir: Path, precision: str = "fp16", hf_repo: str = "",
                      revision: str = "main") -> dict:
    """Export the text side of glyph run MODEL_PATH (a GLY@ run with SigLIP's text tower) as
    `model_<precision>.onnx` + `tokenizer.json` in OUT_DIR (the folder uploaded to Hugging
    Face as HF_REPO). TOWER() returns the torch module input_ids -> the vector in the glyph
    space, not normalized; it is called only when the graph has to be built. Returns the
    manifest's rerank model spec (without the bundle's own settings)."""
    if precision not in F1_PRECISIONS:
        raise ValueError(f"precision must be one of {F1_PRECISIONS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((model_path / "rr_meta.json").read_text())
    length = int(meta["max_len"])
    target = out_dir / f"model_{precision}.onnx"

    def build(fp32: Path) -> None:
        import torch
        fp32.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            torch.onnx.export(tower(), (torch.ones((2, length), dtype=torch.int64),), str(fp32),
                              input_names=["input_ids"], output_names=["text_vector"],
                              dynamic_axes={"input_ids": {0: "batch"}, "text_vector": {0: "batch"}},
                              opset_version=17, dynamo=False)
        _lookup_from_input(fp32)
    _onnx_at_precision(build, out_dir, target, precision)
    tok = json.loads((model_path / "tokenizer.json").read_text(encoding="utf-8"))
    pad = next(t["id"] for t in tok["added_tokens"] if t["content"] == "<pad>")
    tok["padding"] = tok["truncation"] = None
    (out_dir / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")

    def url(name: str) -> str:
        return HF_RESOLVE.format(repo=hf_repo, revision=revision, file=name) if hf_repo else ""
    return {
        "name": f"{meta['run']} (fine-tuned {meta['base_model']} text tower, ONNX {precision})",
        "model": _file_spec(target, url(target.name)),
        "tokenizer": _file_spec(out_dir / "tokenizer.json", url("tokenizer.json")),
        "lowercase": True,
        "max_length": length,
        "pad_to": length,
        "pad_id": pad,
    }


def export_blend(out_dir: Path, names: Sequence[str], matrix: np.ndarray, docs: Optional[Sequence[str]],
                 encoder_spec: dict, rerank_spec: dict, fit: dict, source: str = "",
                 glyphs: Optional[np.ndarray] = None) -> dict:
    """Write a format-2 or format-3 bundle: the first stage's icon matrix (fp16) and a zero
    prior, the second stage's icon side, and the manifest with the blend weight and the gate
    from FIT (rerank_eval.py deploy's deploy_fit.json). The icon side is DOCS for a
    cross-encoder (format 2: `docs.jsonl`, one {"name", "doc"} per line), or GLYPHS for a
    glyph tower (format 3: `glyph.npy`, L2-normalized rows, fp16), in names.txt order."""
    if (docs is None) == (glyphs is None):
        raise ValueError("give either docs (format 2) or glyphs (format 3)")
    if len(docs if glyphs is None else glyphs) != len(names):
        raise ValueError("one document or glyph vector per icon")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    np.save(out_dir / "dense.npy", np.asarray(matrix, dtype=np.float16))
    np.save(out_dir / "prior.npy", np.zeros(len(names), dtype=np.float32))
    if glyphs is None:
        with open(out_dir / "docs.jsonl", "w", encoding="utf-8") as f:
            for n, d in zip(names, docs):
                f.write(json.dumps({"name": n, "doc": d}, ensure_ascii=False) + "\n")
        icon_side, stale = {"docs": "docs.jsonl"}, ("bm25.npz", "glyph.npy")
    else:
        np.save(out_dir / "glyph.npy", np.asarray(glyphs, dtype=np.float16))
        icon_side, stale = {"glyphs": "glyph.npy"}, ("bm25.npz", "docs.jsonl")
    for name in stale:                          # another format's file, from an earlier export
        (out_dir / name).unlink(missing_ok=True)
    files = ["names.txt", "dense.npy", "prior.npy", *icon_side.values()]
    g = fit["gates"][fit["signal"]]
    row = next(t for t in g["table"] if t["min_prob"] == fit["min_prob"])
    manifest = {
        "format": BLEND_FORMAT if glyphs is None else GLYPH_FORMAT,
        "method": "F1+RR" if glyphs is None else "F1+GLY",
        "source": source,
        "descriptions": "v2",
        "icons": "names.txt",
        "encoder": encoder_spec,
        # `inputs` tells the agenda which task fields to send; `views` how they are used
        "query": {"inputs": ["title", "parents"], "views": ["title", "parent"], "fuse": "max",
                  "normalize": "org-plain", "body_chars": 400},
        "dense": {"matrix": "dense.npy", "prior": "prior.npy"},
        "rerank": {**rerank_spec, **icon_side, "k": int(fit["k"]), "query_view": "parent",
                   "weight": float(fit["weight"])},
        "bm25": None,
        "gate": {"signal": fit["signal"],
                 "threshold": g["threshold"] if g["threshold"] is not None else -1e9},
        "gate_fit": {"min_prob": fit["min_prob"], "fitted_on": fit["fitted_on"], "platt": g["platt"],
                     "coverage": row["coverage"], "precision": row["precision"]},
    }
    manifest = {"tag": _tag(out_dir, files, manifest, "F1RR" if glyphs is None else "F1GLY"), **manifest}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --- Scoring with a bundle (the runner's logic, as Matchers) ----------------------

class _DenseMember(Matcher):
    def __init__(self, names, dense, prior, encoder, prefix, name="M1"):
        super().__init__(name=name)
        self.names, self.dense, self.prior = names, dense.astype(np.float32), prior
        self.encoder, self.prefix = encoder, prefix

    def full_scores(self, query_text: str):
        q = self.encoder.encode([query_text], prefix=self.prefix)[0]
        return self.names, self.dense @ q + self.prior


class _BM25Member(Matcher):
    def __init__(self, names, bm25: dict, saturation: float, name="B1"):
        super().__init__(name=name)
        self.names = names
        self.row = {t: i for i, t in enumerate(bm25["vocab"].tolist())}
        self.indptr, self.indices, self.data = bm25["indptr"], bm25["indices"], bm25["data"]
        self.saturation = saturation

    def full_scores(self, query_text: str):
        raw = np.zeros(len(self.names), dtype=np.float32)
        for tok in _tokenize(query_text):
            r = self.row.get(tok)
            if r is not None:
                lo, hi = self.indptr[r], self.indptr[r + 1]
                raw[self.indices[lo:hi]] += self.data[lo:hi]
        scores = raw / (raw + self.saturation)
        scores[raw <= 0] = 0.0
        return self.names, scores


class BundleMatcher(Matcher):
    """Score with an exported bundle, exactly as the agenda's runner does."""

    def __init__(self, bundle_dir: Path, encoder: Optional[OnnxEncoder] = None, name: str = "M3x"):
        super().__init__(name=name)
        bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        names = (bundle_dir / self.manifest["icons"]).read_text(encoding="utf-8").split()
        enc = encoder or OnnxEncoder({**ENCODER, **self.manifest["encoder"]})
        dense = _DenseMember(names, np.load(bundle_dir / self.manifest["dense"]["matrix"]),
                             np.load(bundle_dir / self.manifest["dense"]["prior"]),
                             enc, self.manifest["encoder"]["query_prefix"])
        members: List[Matcher] = []
        if self.manifest.get("bm25"):
            with np.load(bundle_dir / self.manifest["bm25"]["matrix"]) as z:
                members.append(_BM25Member(names, dict(z), self.manifest["bm25"]["saturation"]))
        members.append(dense)
        fusion = self.manifest["fusion"]
        self.gate.threshold = fusion["threshold"]
        self._inner = (HybridMatcher(members, rrf_k=fusion["rrf_k"], name=name)
                       if len(members) > 1 else dense)

    def rank_and_signal(self, query_text: str, top_k: int = 10):
        return self._inner.rank_and_signal(query_text, top_k=top_k)

    def query_for(self, task: dict) -> str:
        return compose_query(task, self.manifest["query"])


# --- Format 2 scoring (the runner's logic) ------------------------------------------

def zscore(x: np.ndarray) -> np.ndarray:
    """Within-list z-scores, as scripts/rerank_eval.py's `zscore`."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-9)


class OnnxCrossEncoder:
    """(query, document) pairs -> one logit each: tokenizer with pair truncation, the
    pairs of one task padded into one batch, the ONNX graph."""

    def __init__(self, spec: dict, cache_dir: Optional[Path] = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cache_dir = cache_dir or (config.CACHE_DIR / "onnx")
        self.tokenizer = Tokenizer.from_file(str(fetch(spec["tokenizer"], cache_dir)))
        self.tokenizer.enable_truncation(spec["max_length"], strategy=spec["truncation"])
        pad = spec["pad_token"]
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(str(fetch(spec["model"], cache_dir)), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch([(query, d) for d in docs])
        feeds = {"input_ids": np.array([e.ids for e in encs], dtype=np.int64),
                 "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64)}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
        return self.session.run(None, feeds)[0].reshape(-1).astype(np.float32)


class OnnxGlyphText:
    """Task text -> one L2-normalized vector in the glyph space: lowercased, cut and padded
    to exactly `pad_to` tokens, no attention mask (as SigLIP was trained), the ONNX graph."""

    def __init__(self, spec: dict, cache_dir: Optional[Path] = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cache_dir = cache_dir or (config.CACHE_DIR / "onnx")
        self.lower = spec["lowercase"]
        self.tokenizer = Tokenizer.from_file(str(fetch(spec["tokenizer"], cache_dir)))
        self.tokenizer.enable_truncation(spec["max_length"])
        self.tokenizer.enable_padding(length=spec["pad_to"], pad_id=spec["pad_id"],
                                      pad_token=self.tokenizer.id_to_token(spec["pad_id"]))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(str(fetch(spec["model"], cache_dir)), opts,
                                            providers=["CPUExecutionProvider"])

    def encode(self, text: str) -> np.ndarray:
        ids = self.tokenizer.encode(text.lower() if self.lower else text).ids
        v = self.session.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0][0]
        return v / max(float(np.linalg.norm(v)), 1e-12)


def views(task: dict, query_spec: dict) -> Tuple[str, Optional[str]]:
    """Format 2's query views: the title, and "parent: title" when the task has a
    nearest parent (None otherwise; the first stage then uses the title view twice)."""
    title = compose_query(task, {**query_spec, "inputs": ["title"]})
    if not task.get("parents"):
        return title, None
    return title, compose_query(task, {**query_spec, "inputs": ["title", "parents"]})


class BlendBundleMatcher:
    """Score with a format-2 bundle, exactly as the agenda's runner does. Format 3 changes
    only the second stage (`GlyphBundleMatcher`).

    `decide_task(task)` -> {"icon": name or None, "top": the k names in the shown order
    (blended; the first stage's order when the gate stopped before the cross-encoder),
    "signal": the gate's signal, "signals": every signal computed}."""

    FORMAT = BLEND_FORMAT

    def __init__(self, bundle_dir: Path, encoder=None, second=None):
        bundle_dir = Path(bundle_dir)
        m = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        if m.get("format") != self.FORMAT:
            raise ValueError(f"{bundle_dir}: not a format-{self.FORMAT} bundle")
        self.manifest = m
        self.names = (bundle_dir / m["icons"]).read_text(encoding="utf-8").split()
        self.dense = np.load(bundle_dir / m["dense"]["matrix"]).astype(np.float32)
        self.prior = np.load(bundle_dir / m["dense"]["prior"]).astype(np.float32)
        self._load_icon_side(bundle_dir)
        self.encoder = encoder or OnnxEncoder({**ENCODER, **m["encoder"]})
        self._second = second
        self.second_loads = 0

    def _load_icon_side(self, bundle_dir: Path) -> None:
        rows = [json.loads(x) for x in
                (bundle_dir / self.manifest["rerank"]["docs"]).read_text(encoding="utf-8").splitlines() if x]
        if [r["name"] for r in rows] != self.names:
            raise ValueError("docs.jsonl is not in names.txt order")
        self.docs = [r["doc"] for r in rows]

    def _open_second(self):
        return OnnxCrossEncoder(self.manifest["rerank"])

    @property
    def second(self):
        """The second stage's model, loaded when a task first needs it."""
        if self._second is None:
            self._second = self._open_second()
            self.second_loads += 1
        return self._second

    def second_scores(self, query: str, icons: Sequence[int]) -> np.ndarray:
        """The second stage's score of each icon (row indices) for QUERY."""
        return self.second.score(query, [self.docs[i] for i in icons])

    def first_stage(self, title: str, parent: Optional[str]) -> np.ndarray:
        prefix = self.manifest["encoder"]["query_prefix"]
        qt = self.encoder.encode([title], prefix=prefix)[0]
        st = self.dense @ qt + self.prior
        if parent is None or parent == title:
            return st
        qp = self.encoder.encode([parent], prefix=prefix)[0]
        return np.maximum(st, self.dense @ qp + self.prior)

    def decide_task(self, task: dict) -> dict:
        from .methods.base import standardized_confidence
        title, parent = views(task, self.manifest["query"])
        if not title:
            return {"icon": None, "top": [], "signal": None, "signals": {}}
        rr, gate = self.manifest["rerank"], self.manifest["gate"]
        f = self.first_stage(title, parent)
        top = np.argsort(-f)[: rr["k"]]
        sig = {"first_z": standardized_confidence(f)}
        if gate["signal"] == "first_z" and sig["first_z"] < gate["threshold"]:
            return {"icon": None, "top": [self.names[i] for i in top], "signal": sig["first_z"],
                    "signals": sig}
        query = parent if (parent is not None and rr["query_view"] == "parent") else title
        ce = self.second_scores(query, top)
        w = rr["weight"]
        s = w * zscore(ce) + (1 - w) * zscore(f[top])
        order = np.argsort(-s, kind="stable")
        sig["blend_z"] = float(s[order[0]])
        if self.FORMAT == BLEND_FORMAT:
            sig["ce_top"] = float(ce.max())
        shown = sig[gate["signal"]] >= gate["threshold"]
        names = [self.names[top[i]] for i in order]
        return {"icon": names[0] if shown else None, "top": names, "signal": sig[gate["signal"]],
                "signals": sig, "second": [float(ce[i]) for i in order]}


class GlyphBundleMatcher(BlendBundleMatcher):
    """Score with a format-3 bundle: the second stage is cos(task text, glyph)."""

    FORMAT = GLYPH_FORMAT

    def _load_icon_side(self, bundle_dir: Path) -> None:
        self.glyphs = np.load(bundle_dir / self.manifest["rerank"]["glyphs"]).astype(np.float32)
        if len(self.glyphs) != len(self.names):
            raise ValueError("glyph.npy does not have one row per icon")

    def _open_second(self):
        return OnnxGlyphText(self.manifest["rerank"])

    def second_scores(self, query: str, icons: Sequence[int]) -> np.ndarray:
        return self.glyphs[icons] @ self.second.encode(query)


MATCHERS = {BUNDLE_FORMAT: BundleMatcher, BLEND_FORMAT: BlendBundleMatcher, GLYPH_FORMAT: GlyphBundleMatcher}


def load_bundle(bundle_dir: Path, **kw):
    """The matcher for a bundle of any format."""
    fmt = json.loads((Path(bundle_dir) / "manifest.json").read_text(encoding="utf-8")).get("format", 1)
    if fmt not in MATCHERS:
        raise ValueError(f"{bundle_dir}: bundle format {fmt} is not supported")
    return MATCHERS[fmt](bundle_dir, **kw)
