"""Retail Visual Search - upload a product photo, get the 10 most similar products.

    python app.py            # http://localhost:7860

Set PGVECTOR_DSN to add the pgvector backend next to the two FAISS ones.
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image

from rvs import config
from rvs.bootstrap import ensure_artifacts
from rvs.search import SearchEngine, SearchResult

ROOT = Path(__file__).parent
ensure_artifacts()
engine = SearchEngine()

MODEL_CHOICES = [(config.MODELS[k].label, k) for k in engine.model_keys]
BACKEND_LABELS = {"faiss-flat": "FAISS Flat (exact)", "faiss-hnsw": "FAISS HNSW", "pgvector-hnsw": "pgvector HNSW"}
BACKEND_CHOICES = [(BACKEND_LABELS[b], b) for b in engine.backend_names]
DEFAULT_MODEL = "siglip" if "siglip" in engine.model_keys else engine.model_keys[0]
DEFAULT_BACKEND = "pgvector-hnsw" if "pgvector-hnsw" in engine.backend_names else "faiss-hnsw"
EXAMPLES = sorted((ROOT / "examples").glob("*.jpg"))
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text()) if (ROOT / "results" / "metrics.json").exists() else None


# ----------------------------------------------------------------------------- rendering
@lru_cache(maxsize=4096)
def thumb(path: str, size: int = 240) -> str:
    """Gallery thumbnail as a data URI (keeps the app free of static-file plumbing)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cards_html(res: SearchResult, compact: bool = False) -> str:
    cards = []
    for h in res.hits:
        pct = max(0.0, min(1.0, h.score)) * 100
        sub = " · ".join(x for x in (html.escape(h.brand), html.escape(h.aisle)) if x)
        cards.append(f"""
        <a class="rvs-card" href="{html.escape(h.product_url)}" target="_blank" rel="noopener">
          <div class="rvs-img"><img src="{thumb(str(h.image_path))}" alt="{html.escape(h.name)}" loading="lazy">
            <span class="rvs-rank">{h.rank}</span></div>
          <div class="rvs-body">
            <div class="rvs-score"><span>{h.score:.3f}</span>
              <div class="rvs-bar"><i style="width:{pct:.0f}%"></i></div></div>
            <div class="rvs-name">{html.escape(h.name)}</div>
            <div class="rvs-sub">{sub}</div>
          </div>
        </a>""")
    cls = "rvs-grid rvs-compact" if compact else "rvs-grid"
    return f'<div class="{cls}">{"".join(cards)}</div>'


def stats_html(res: SearchResult) -> str:
    spec = config.MODELS[res.model]
    tiles = [
        ("Embed", f"{res.embed_ms:.0f} ms", f"{spec.label} on {engine.device.upper()}"),
        ("Search", f"{res.search_ms:.2f} ms", BACKEND_LABELS[res.backend]),
        ("Total", f"{res.total_ms:.0f} ms", "upload to ranked results"),
        ("Index", f"{res.n_indexed:,}", f"products · {res.dim}-d cosine"),
    ]
    return '<div class="rvs-stats">' + "".join(
        f'<div class="rvs-stat"><div class="rvs-k">{k}</div><div class="rvs-v">{v}</div>'
        f'<div class="rvs-d">{html.escape(d)}</div></div>' for k, v, d in tiles) + "</div>"


def raw_json(res: SearchResult) -> dict:
    return {
        "model": config.MODELS[res.model].hf_id, "backend": res.backend, "metric": "cosine",
        "embed_ms": round(res.embed_ms, 2), "search_ms": round(res.search_ms, 3),
        "results": [{"rank": h.rank, "score": round(h.score, 4), "gallery_id": h.idx,
                     "barcode": h.code, "brand": h.brand, "name": h.name} for h in res.hits],
    }


EMPTY = '<div class="rvs-empty">Upload a product photo or pick an example to search the catalogue.</div>'


# ----------------------------------------------------------------------------- handlers
def run_search(image, model, backend, k):
    if image is None:
        return "", EMPTY, None
    res = engine.search(image, model=model, backend=backend, k=int(k))
    return stats_html(res), cards_html(res), raw_json(res)


def run_compare(image, backend):
    if image is None:
        return EMPTY
    blocks = []
    for key in engine.model_keys:
        res = engine.search(image, model=key, backend=backend, k=5)
        spec = config.MODELS[key]
        blocks.append(
            f'<div class="rvs-cmp"><div class="rvs-cmp-head"><b>{spec.label}</b>'
            f'<span>{spec.dim}-d · embed {res.embed_ms:.0f} ms · search {res.search_ms:.2f} ms</span></div>'
            f"{cards_html(res, compact=True)}</div>")
    return "".join(blocks)


def benchmark_md() -> str:
    if not METRICS:
        return "_Run `scripts/04_evaluate.py` to generate the benchmark._"
    lines = [
        f"**{METRICS['n_queries']:,} held-out phone photos** searched against **{METRICS['n_gallery']:,} products**. "
        "Each query is a different photograph of a product in the index, so there is exactly one right answer.",
        "",
        "| Model | Index | Recall@1 | Recall@10 | Search p50 | Search p95 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in METRICS["models"].values():
        for name, r in m["sets"]["phone"].items():
            lines.append(f"| {m['label']} | {name} | {r['recall@1']:.1%} | {r['recall@10']:.1%} | "
                         f"{r['latency_ms_p50']:.2f} ms | {r['latency_ms_p95']:.2f} ms |")
    lines += ["", f"Measured on {METRICS['hardware']['cpu']}. Full method, robustness tests and failure analysis are in the README."]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- UI
CSS = """
.gradio-container {max-width: 1280px !important}
.rvs-hero {padding: 6px 2px 2px}
.rvs-hero h1 {font-size: 30px; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 6px}
.rvs-hero p {margin: 0; color: var(--body-text-color-subdued); font-size: 15px; max-width: 820px; line-height: 1.5}
.rvs-chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px}
.rvs-chips span {font-size: 12.5px; padding: 4px 10px; border-radius: 999px;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary)}
.rvs-stats {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 4px}
.rvs-stat {padding: 12px 14px; border-radius: 12px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary)}
.rvs-k {font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em; color: var(--body-text-color-subdued)}
.rvs-v {font-size: 24px; font-weight: 650; font-variant-numeric: tabular-nums; line-height: 1.25}
.rvs-d {font-size: 12px; color: var(--body-text-color-subdued); white-space: nowrap; overflow: hidden; text-overflow: ellipsis}
.rvs-grid {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px}
.rvs-card {display: block; border-radius: 12px; overflow: hidden; text-decoration: none !important;
  color: var(--body-text-color) !important; background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary); transition: transform .12s ease, box-shadow .12s ease}
.rvs-card:hover {transform: translateY(-2px); box-shadow: 0 6px 18px rgba(0,0,0,.12)}
.rvs-img {position: relative; aspect-ratio: 1; background: #fff; display: flex; align-items: center; justify-content: center}
.rvs-img img {max-width: 100%; max-height: 100%; object-fit: contain}
.rvs-rank {position: absolute; top: 8px; left: 8px; min-width: 24px; height: 24px; padding: 0 6px; border-radius: 12px;
  background: rgba(17,24,39,.82); color: #fff; font-size: 12.5px; font-weight: 600; display: flex;
  align-items: center; justify-content: center}
.rvs-body {padding: 9px 11px 11px}
.rvs-score {display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 650; font-variant-numeric: tabular-nums}
.rvs-bar {flex: 1; height: 5px; border-radius: 3px; background: var(--border-color-primary); overflow: hidden}
.rvs-bar i {display: block; height: 100%; background: var(--color-accent); border-radius: 3px}
.rvs-name {margin-top: 6px; font-size: 13px; line-height: 1.3; display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; min-height: 2.6em}
.rvs-sub {margin-top: 3px; font-size: 11.5px; color: var(--body-text-color-subdued); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis}
.rvs-empty {padding: 56px 20px; text-align: center; color: var(--body-text-color-subdued);
  border: 1px dashed var(--border-color-primary); border-radius: 12px}
.rvs-cmp {margin-bottom: 18px}
.rvs-cmp-head {display: flex; justify-content: space-between; align-items: baseline; margin: 0 2px 8px; font-size: 15px}
.rvs-cmp-head span {font-size: 12.5px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums}
@media (max-width: 900px) {.rvs-grid {grid-template-columns: repeat(2, minmax(0, 1fr))}
  .rvs-stats {grid-template-columns: repeat(2, minmax(0, 1fr))}}
"""

HERO = f"""
<div class="rvs-hero">
  <h1>Retail Visual Search</h1>
  <p>Upload a photo of a pharmacy or grocery product. It is embedded with a vision model, matched by cosine
  similarity against a vector index of {len(engine.meta):,} products, and the ten nearest neighbours come back
  with their scores and the time each stage took.</p>
  <div class="rvs-chips">
    <span>{len(engine.meta):,} products indexed</span>
    <span>{" · ".join(l for l, _ in MODEL_CHOICES)}</span>
    <span>{" · ".join(l for l, _ in BACKEND_CHOICES)}</span>
    <span>Open Food Facts + Open Beauty Facts images</span>
  </div>
</div>
"""

ABOUT = """
### How a query runs
1. **Embed** - the upload is EXIF-rotated, resized and passed through the vision tower of the chosen model.
   The output vector is L2-normalised, so inner product equals cosine similarity.
2. **Search** - the vector is sent to the chosen index. *FAISS Flat* compares against every product (exact).
   *FAISS HNSW* and *pgvector HNSW* walk a graph and touch only a small fraction of them (approximate).
3. **Rank** - the ten closest products are returned with their cosine score.

### What is in the index
One front-of-pack image per product from [Open Food Facts](https://world.openfoodfacts.org) and
[Open Beauty Facts](https://world.openbeautyfacts.org) (US products: snacks, drinks, candy, vitamins and
supplements, personal care). The example photos are **held out**: they are different photographs of products
that are in the index, taken by contributors on their phones.

Data: Open Food Facts contributors, ODbL (database) and CC BY-SA (images).
"""

with gr.Blocks(title="Retail Visual Search") as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Search"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300):
                    image = gr.Image(type="pil", label="Product photo", sources=["upload", "webcam", "clipboard"], height=330)
                    model = gr.Radio(MODEL_CHOICES, value=DEFAULT_MODEL, label="Embedding model")
                    backend = gr.Radio(BACKEND_CHOICES, value=DEFAULT_BACKEND, label="Vector index")
                    topk = gr.Slider(5, 20, value=10, step=5, label="Results")
                    go = gr.Button("Search", variant="primary")
                    if EXAMPLES:
                        gr.Examples([[str(p)] for p in EXAMPLES], inputs=[image], examples_per_page=12,
                                    label="Held-out phone photos (not in the index)")
                with gr.Column(scale=9):
                    stats = gr.HTML()
                    results = gr.HTML(EMPTY)
                    with gr.Accordion("Raw response", open=False):
                        raw = gr.JSON(label=None)
            inputs, outputs = [image, model, backend, topk], [stats, results, raw]
            go.click(run_search, inputs, outputs)
            for trigger in (image.change, model.change, backend.change, topk.release):
                trigger(run_search, inputs, outputs, show_progress="minimal")

        with gr.Tab("Compare models"):
            gr.Markdown("The same photo through all three embedding models, top five each. "
                        "Uses the photo from the Search tab.")
            with gr.Row():
                cmp_backend = gr.Radio(BACKEND_CHOICES, value=DEFAULT_BACKEND, label="Vector index", scale=3)
                cmp_go = gr.Button("Compare", variant="primary", scale=1)
            cmp_out = gr.HTML(EMPTY)
            cmp_go.click(run_compare, [image, cmp_backend], cmp_out)

        with gr.Tab("Benchmark"):
            gr.Markdown(benchmark_md())
            for name in ("recall_light.png", "robustness_light.png"):
                if (config.FIGURES / name).exists():
                    gr.Image(str(config.FIGURES / name), show_label=False, container=False)

        with gr.Tab("How it works"):
            gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", 7860)),
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                             font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]),
        css=CSS,
    )
