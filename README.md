<p align="center">
  <img src="docs/img/banner.png" alt="Retail Visual Search: photo in, ten most similar products out" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/sanjivsridhar01/retail-visual-search-index"><img alt="Prebuilt index on the Hugging Face Hub" src="docs/img/badges/index.svg"></a>
  <a href="https://github.com/Sanjiv01/retail-visual-search/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Sanjiv01/retail-visual-search/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="docs/img/badges/python.svg">
  <img alt="Embeddings" src="docs/img/badges/embeddings.svg">
  <img alt="Indexes" src="docs/img/badges/indexes.svg">
  <a href="LICENSE"><img alt="MIT licence" src="docs/img/badges/licence.svg"></a>
</p>

Upload a photo of a pharmacy or grocery product and get back the ten most visually similar products from a
10,000-item catalogue, with the cosine score of each match and the time each stage took. The whole path is here
and measured: images to embeddings, embeddings to a vector index, an upload flow on top, and a retrieval
benchmark on 1,500 real phone photos.

The app runs CLIP, SigLIP 2 and DINOv2 against FAISS Flat, FAISS HNSW and pgvector, switchable per query.
It runs on your own machine, natively or as [one Docker container](#run-it) that holds the app, the models, the
index and its own Postgres. The recording and screenshots below are from a local run.

<p align="center">
  <img src="docs/img/demo.gif" alt="Uploading a phone photo and getting ranked matches with scores and latency" width="92%">
</p>

## The app

**Search.** Upload, paste or shoot a photo, pick the embedding model and the index, and get the ten nearest
products with their cosine scores. The tiles show what that one query cost: embedding, search and total.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/app_search_dark.png">
  <img src="docs/img/app_search_light.png" alt="Search tab: a phone photo of a barbecue sauce bottle, the model and index selectors, latency tiles and the ten ranked matches with scores" width="100%">
</picture>

**Compare models.** The same photo through all three encoders, top five each, with per-model timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/app_compare_dark.png">
  <img src="docs/img/app_compare_light.png" alt="Compare tab: top five results for the same photo from CLIP, SigLIP 2 and DINOv2" width="100%">
</picture>

The app also has a Benchmark tab with the numbers below and a raw JSON view of every response. Timings in the
screenshots are single queries from a browser session; the medians over 1,500 queries are in the tables.

## Results at a glance

1,500 held-out phone photos, each searched against 10,000 products. Every query has exactly one right answer:
the same product, photographed separately.

| | CLIP ViT-B/32 | **SigLIP 2 B/16** | DINOv2 ViT-B/14 |
|---|---:|---:|---:|
| **Recall@1** (right product is the top hit) | 62.5% | **81.5%** | 48.7% |
| **Recall@10** (right product is on the first screen) | 79.0% | **92.5%** | 66.1% |
| Embed one photo, CPU / GPU | 39 ms / 10 ms | 123 ms / 15 ms | 161 ms / 16 ms |
| Search 10k vectors: FAISS HNSW / pgvector HNSW | 0.6 ms / 3.3 ms | 0.7 ms / 3.9 ms | 0.4 ms / 3.0 ms |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/recall_dark.png">
  <img src="docs/img/recall_light.png" alt="Recall at 1, 5 and 10 for CLIP, SigLIP 2 and DINOv2" width="100%">
</picture>

Three things the numbers say:

1. **The embedding model decides the quality.** SigLIP 2 beats CLIP by 19 points of recall@1 and DINOv2 by 33.
   Packaging is told apart by its print, and the two text-supervised models read it; DINOv2 keys on shape and scene.
2. **The index barely changes quality.** HNSW gives up about one point of recall against exact search, in FAISS and in pgvector alike.
3. **At this size the index does not decide speed either.** With any of the indexed backends, embedding the photo is over 90% of a query's time. Choose the index for how it will be operated, and for how it behaves at 100 times the size ([scaling](#scaling-to-millions-of-images)).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pipeline_dark.png">
  <img src="docs/img/pipeline_light.png" alt="Offline: product images are embedded by a vision encoder into unit-length vectors and indexed in FAISS Flat, FAISS HNSW and pgvector HNSW. Online: an uploaded photo goes through the same encoder and the top ten by cosine similarity are returned with scores and latency." width="100%">
</picture>

Vectors are unit length everywhere, so inner product equals cosine similarity and all backends return the
same, directly comparable scores. [`rvs/models.py`](rvs/models.py) wraps the three encoders behind one
`embed()` call, [`rvs/indexes.py`](rvs/indexes.py) wraps the indexes behind one `search()` call, and
[`app.py`](app.py) is the Gradio upload flow on top of [`rvs/search.py`](rvs/search.py).

## The test set: real phone photos with a known answer

The catalogue is one front-of-pack image for each of 10,000 US products from
[Open Food Facts](https://world.openfoodfacts.org) and [Open Beauty Facts](https://world.openbeautyfacts.org):
personal care, vitamins and supplements, snacks, candy, drinks and pantry goods.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dataset_dark.png">
  <img src="docs/img/dataset_light.png" alt="Gallery products by aisle" width="62%">
</picture>

Those images are uploaded by volunteers from their phones, in kitchens, in cars and in shop aisles. About 6,000 of the
469,000 usable US products have a **second, different photograph** of the front of the pack. For 1,500 of them
that second photo is held out of the index and used as the query, and the ground truth is the catalogue row with
the same barcode. Each query is run in two forms: the raw upload as the contributor shot it, and the version an
editor cropped to the pack. Recall barely moves between them (81.5% vs 82.1% for SigLIP 2), so the headline numbers
use the raw photo. These photos were taken by Open Food Facts contributors, not by me; to test your own, drop
them into the demo.

With one right answer per query, recall@k is the share of queries whose product appears in the top k. The 95%
interval on recall@1 is about ±2 points at this sample size.

## Models and indexes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/latency_dark.png">
  <img src="docs/img/latency_light.png" alt="Search latency by index and model" width="100%">
</picture>

<details>
<summary><b>Full table: 3 models × 4 index configurations</b></summary>

<!-- TABLE:INDEXES:START -->
| Model | Index | Recall@1 | Recall@10 | Top-10 agreement with exact | Search p50 | Search p95 | Query end-to-end, CPU | Build | Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | FAISS Flat (exact) | 62.5% | 79.0% | 100.0% | 3.36 ms | 4.22 ms | 43 ms | 0.01 s | 20 MB |
| CLIP ViT-B/32 | FAISS HNSW | 61.3% | 77.3% | 99.3% | 0.57 ms | 0.88 ms | 40 ms | 0.39 s | 23 MB |
| CLIP ViT-B/32 | pgvector exact scan | 62.5% | 79.0% | 100.0% | 43.95 ms | 67.21 ms | 83 ms | (same table) | 29 MB table |
| CLIP ViT-B/32 | pgvector HNSW | 61.5% | 77.5% | 99.1% | 3.34 ms | 4.74 ms | 43 ms | 6.1 s | 29 MB table + 27 MB index |
| SigLIP 2 B/16 | FAISS Flat (exact) | 81.5% | 92.5% | 100.0% | 3.55 ms | 4.75 ms | 127 ms | 0.02 s | 31 MB |
| SigLIP 2 B/16 | FAISS HNSW | 80.9% | 91.7% | 99.5% | 0.71 ms | 1.07 ms | 124 ms | 1.15 s | 33 MB |
| SigLIP 2 B/16 | pgvector exact scan | 81.5% | 92.5% | 100.0% | 58.99 ms | 76.22 ms | 182 ms | (same table) | 42 MB table |
| SigLIP 2 B/16 | pgvector HNSW | 81.1% | 91.9% | 99.6% | 3.87 ms | 5.30 ms | 127 ms | 8.7 s | 42 MB table + 41 MB index |
| DINOv2 ViT-B/14 | FAISS Flat (exact) | 48.7% | 66.1% | 100.0% | 4.22 ms | 5.62 ms | 165 ms | 0.02 s | 31 MB |
| DINOv2 ViT-B/14 | FAISS HNSW | 48.6% | 65.8% | 99.7% | 0.44 ms | 0.80 ms | 162 ms | 0.86 s | 33 MB |
| DINOv2 ViT-B/14 | pgvector exact scan | 48.7% | 66.1% | 100.0% | 61.88 ms | 79.90 ms | 223 ms | (same table) | 42 MB table |
| DINOv2 ViT-B/14 | pgvector HNSW | 48.6% | 65.7% | 99.8% | 3.03 ms | 4.33 ms | 164 ms | 6.1 s | 42 MB table + 41 MB index |
<!-- TABLE:INDEXES:END -->

Measured on an Intel Core Ultra 7 255H laptop (RTX 5060 for the GPU column), one query at a time after a warm-up,
FAISS with its default thread count. Postgres 17 with pgvector runs in Docker on the same machine, so its
figures include a local network round trip. "End-to-end" is CPU embedding plus search. Recall is deterministic;
the latencies are from one run on a laptop and moved by tens of percent between runs, so read them as magnitudes.
HNSW parameters: FAISS `M=32, efConstruction=200, efSearch=64`; pgvector `m=16, ef_construction=128, ef_search=64`.

</details>

- **FAISS Flat** compares the query with every vector. It is exact, needs no tuning, and at 10k takes 3 to 4 ms.
- **FAISS HNSW** is five to ten times faster and returns 99.3 to 99.7% of the exact top ten.
- **pgvector HNSW** matches FAISS HNSW on recall and takes 3 to 4 ms instead of under 1 ms. A bare `SELECT 1`
  round trip to the same container is 0.4 to 0.7 ms and Postgres reports about 2 ms of execution, so the cost is
  the database doing the work (planning, walking the graph page by page), not the wire. In exchange the vectors live in the same database as price, stock
  and planogram data, with transactions, SQL filters and backups already solved.
- **pgvector without an index** is the one slow configuration (44 to 62 ms). A 512- or 768-d vector is too big
  for Postgres to keep inline, so every vector sits in TOAST storage (0.5 MB of heap against 28 to 42 MB of
  TOAST) and a sequential scan has to fetch all 10,000. It is exact, and it is the reason the index exists.

## Robustness: what a bad photo costs

Each phone photo was re-run under eight corruptions (synthetic, applied to the real photos, fixed seed):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/corruptions_dark.png">
  <img src="docs/img/corruptions_light.png" alt="One query photo under each corruption" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/robustness_dark.png">
  <img src="docs/img/robustness_light.png" alt="Recall at 1 under each corruption for each model" width="78%">
</picture>

- **Framing matters most.** A crop pushed into a corner loses 22 to 38 points for every model. Finding and
  cropping the product before embedding is the highest-value addition to this pipeline.
- **CLIP cannot read sideways.** A 90° rotation drops it from 62.5% to 21.9%. SigLIP 2 loses 5 points. Phone
  uploads carry EXIF orientation, which the app applies before embedding, but a pack lying on its side still arrives rotated.
- **Glare and blur are real costs** (12 and 22 points for SigLIP 2) because they erase the print the model relies on.
- **Perspective skew is nearly free** (1 to 4 points) and a 15° tilt costs 4 to 8.

## What results look like

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/examples_dark.png">
  <img src="docs/img/examples_light.png" alt="Four phone-photo queries with their top five results" width="100%">
</picture>

## Where it goes wrong

SigLIP 2 misses the top spot on 278 of the 1,500 phone photos. In 165 of those the right product is still in
the top ten. I read a random sample of 28 misses; they fall into four groups.

| What happened | In sample | |
|---|---:|---|
| **Same product, other listing or variant** | 12 of 28 | The catalogue holds the product under a second barcode, or in another size or flavour, and that entry ranks first. Most of these are ranks 2 to 10. |
| **Look-alikes or a poor catalogue photo** | 8 of 28 | Generic packs (bread, produce, bagged potatoes), or a catalogue image that is dark, tiny or cluttered. |
| **Wrong side of the pack** | 6 of 28 | The query or the catalogue image is the nutrition panel or the barcode, so there is nothing shared to match on. |
| **The label is wrong** | 2 of 28 | The barcode's catalogue image is a different product. The search result is right and is scored as a miss. |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/failures_dark.png">
  <img src="docs/img/failures_light.png" alt="Five failure cases with the returned results, the correct answer and the reason" width="100%">
</picture>

Two more cuts of the same errors: when the top hit is wrong it is still the right brand 28% of the time, and
vitamins and supplements have the lowest recall@1 of any aisle (64%, n=45) but 93% recall@10, because one
brand's bottles differ only in a line of text. Visual similarity gets a shopper to the right shelf; telling
variants apart needs the text on the label.

## Scaling to millions of images

10,000 vectors is small enough that everything is fast. To see where the choices start to matter, the real
SigLIP 2 vectors were padded out to 100k and 1M with jittered look-alike copies (synthetic, cosine 0.6 to 0.9
to a real product) and the real phone-photo queries were run again, still looking for the real product.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scale_dark.png">
  <img src="docs/img/scale_light.png" alt="Latency, recall and memory for Flat, HNSW and IVF-PQ at 10k, 100k and 1M vectors" width="100%">
</picture>

| Catalogue size | What I would run | What was measured |
|---|---|---|
| Up to about 100k | Exact search (FAISS Flat), or pgvector HNSW if the vectors should live beside product data | Exact search takes 10 ms at 100k and has nothing to tune. |
| Around 1M | HNSW with a wider search | Exact search takes 123 ms a query. HNSW at `efSearch=64` answers in 1.1 ms but finds the true product 77% of the time against 92% for exact; at `efSearch=512` it is back to 91% in 7.5 ms. It needs 3.3 GB of RAM per million 768-d vectors. |
| 10M and beyond | IVF-PQ, then re-rank the top hundred on full vectors | 72 MB per million vectors (43 times smaller), 4 ms, 89% against 92%. Re-ranking is the standard way to close that gap; I did not measure it here. |

The lesson from the middle row: an HNSW setting that is fine at 10k silently loses 15 points of recall at 1M.
The search width has to be re-tuned against a labelled query set as the catalogue grows, which is what the
benchmark in this repository is for.

**Batching embedding generation.** Bulk embedding ran at 120 images a second for SigLIP 2 on one laptop GPU,
JPEG decoding included, so a million images is about 2.3 hours on this machine. The job is embarrassingly
parallel: shard the image list, run one worker per GPU with large batches and half precision, and write
vectors to per-shard files keyed by product id and model version so a failed shard is retried alone.
[`scripts/02_embed.py`](scripts/02_embed.py) is the single-GPU version of that (thread-pool decoding, batches of 64, one `.npy` per model).

**Re-indexing.**
- *New products* are appended. HNSW takes inserts in both FAISS and pgvector, and in Postgres the insert is in the same transaction as the product row.
- *Removed or re-photographed products* are a plain `DELETE` or `UPDATE` in pgvector. FAISS HNSW cannot delete, so stale ids are filtered at query time and the index is rebuilt on a schedule.
- *A new embedding model* changes every vector. Embed into a new table, build its index beside the live one, run this benchmark on both, then switch reads. The 1M-vector HNSW build took 7 minutes on a laptop, so a full rebuild stays practical well past 10M.
- *IVF indexes* also need their centroids retrained when the catalogue mix drifts.

## Trade-offs and what I would do next

- **Model cost vs quality.** SigLIP 2 takes 123 ms per photo on CPU against CLIP's 39 ms and buys 19 points of
  recall@1. On a GPU all three cost 10 to 16 ms, so with a GPU there is little reason to pick CLIP.
- **One vector per product.** The index holds a single front image per product. Indexing every photo of a product
  (back, side, older packaging) would directly fix the wrong-side failures, at a few times the storage.
- **No detector.** The app embeds the whole frame. The crop results say a product detector in front of the
  encoder is the next thing to build, and it is also what turns this into shelf-photo search.
- **Off-the-shelf weights.** Nothing here is fine-tuned. A contrastive fine-tune on same-product photo pairs
  (the dataset has 6,000 of them) is the direct lever on variant confusion, along with OCR text as a second signal.
- **DINOv2 pooling.** I checked that its low score is not a pooling artefact: the CLS token (used here) scores
  48.7% recall@1, mean-pooled patch tokens 40.3%, and both concatenated 48.0%.
- **Index-time and query-time preprocessing must match.** The first container build left out `torchvision`,
  so the library quietly resized query images by a different code path than the one that embedded the catalogue.
  Nothing errored; cosine scores drifted by up to 0.003, enough to reorder the top ten in 3 of 10 spot checks.
  With it installed, 35 of 36 checks return the identical top ten and scores agree to 0.0004 (the remainder is
  CPU against GPU arithmetic). The preprocessing has to be versioned with the vectors, like the model.
- **Ground truth is noisy.** Duplicate listings and wrong labels mean true recall is a little higher than reported.
  I left them in rather than clean the test set after seeing the results.

## Run it

**Everything in one container** (app, three models, the index, and Postgres with pgvector):

```bash
git clone https://github.com/Sanjiv01/retail-visual-search && cd retail-visual-search
docker build -t retail-visual-search .
docker run --rm -p 7860:7860 retail-visual-search       # http://localhost:7860, ready in about 40 s
```

The build downloads the prebuilt index (embeddings, metadata and thumbnails, about 400 MB) from the
[Hugging Face Hub](https://huggingface.co/datasets/sanjivsridhar01/retail-visual-search-index) and the model
weights.

**Or without Docker** (FAISS backends only, add the two `docker compose` lines for pgvector):

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py                                            # http://localhost:7860

docker compose up -d                                     # optional: Postgres + pgvector on port 5433
PGVECTOR_DSN=postgresql://postgres:postgres@localhost:5433/rvs python app.py
```

<details>
<summary><b>Rebuild everything from scratch</b></summary>

```bash
pip install -r requirements-dev.txt
python scripts/00_extract_metadata.py     # product + image metadata from the OFF parquet exports (8 GB download)
python scripts/01_build_dataset.py        # pick 10k products + 1.5k query photos, download images
python scripts/02_embed.py                # 3 models x (gallery, queries, 8 corruptions)
python scripts/03_build_indexes.py        # FAISS Flat, FAISS HNSW, pgvector HNSW
python scripts/04_evaluate.py             # recall@k, latency, robustness -> results/
python scripts/06_scale_benchmark.py      # 10k / 100k / 1M
python scripts/analyze_errors.py --model siglip
python scripts/05_figures.py && python scripts/make_tables.py
pytest -q                                 # 17 tests; the pgvector one needs PGVECTOR_DSN
```

</details>

## Repository map

```
app.py                  Gradio app: upload, search, compare models, benchmark tab
rvs/models.py           CLIP / SigLIP 2 / DINOv2 vision towers -> unit-norm embeddings
rvs/indexes.py          FAISS Flat, FAISS HNSW, pgvector (exact + HNSW) behind one search()
rvs/search.py           query engine with per-stage timing
rvs/augment.py          the eight phone-photo corruptions
scripts/00-07_*.py      data, embedding, indexing, evaluation, figures, scale test, screenshots
results/                metrics.json, benchmark.csv, robustness.csv, scale.json, tables.md
tests/                  index backends vs brute force, corruptions, dataset parsing
Dockerfile, start.sh    one-container demo: app + Postgres/pgvector
```

## Data and licences

Product data and images come from [Open Food Facts](https://world.openfoodfacts.org) and
[Open Beauty Facts](https://world.openbeautyfacts.org) and their contributors: the database under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/), the images under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Brand names and packaging belong to their
owners and appear only as retrieval test data. Model weights: CLIP (OpenAI, MIT), SigLIP 2 (Google, Apache 2.0),
DINOv2 (Meta, Apache 2.0). Code in this repository is MIT licensed.
