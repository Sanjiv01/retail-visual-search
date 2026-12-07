"""Step 1 - choose products, download images, write the gallery/query tables.

Gallery   one front-of-pack image per product (the catalogue the app searches).
Queries   products that have a *second, different photograph* of the front of the
          pack (Open Food Facts keeps one selected front image per language, and
          each records which uploaded photo it came from). That second photo is
          held out of the index and used as the query, in two forms:
            clean  the editor-cropped image             (front_xx.<rev>.400.jpg)
            phone  the raw upload it was cropped from   (<imgid>.400.jpg)
          Ground truth = the gallery row of the same barcode.

Outputs under artifacts/:
    metadata.parquet   idx, code, name, brand, aisle, source, image, product_url, image_url
    queries.parquet    qid, code, gallery_idx, clean_image, phone_image, ...
    images/gallery/*.jpg, images/queries/{clean,phone}/*.jpg
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402

HOSTS = {"food": "openfoodfacts.org", "beauty": "openbeautyfacts.org"}
UA = {"User-Agent": "retail-visual-search-demo/0.1 (research prototype)"}
MIN_SIDE = 350          # px on the full-resolution image; drops thumbnails-only products
# Community data: keep product names with profanity out of a catalogue that gets shown in a demo.
BLOCKLIST = re.compile(r"(?<![a-z])(fuck|shit(?!ake)|bitch|cunt|pussy|dildo|porn)", re.I)

# First match wins. Tags are Open Food Facts taxonomy ids without the "en:" prefix.
AISLES: list[tuple[str, set[str]]] = [
    ("Vitamins & supplements", {"dietary-supplements", "vitamins", "protein-powders", "food-supplements",
                                "bodybuilding-supplements", "meal-replacements"}),
    ("Baby", {"baby-foods", "baby-milks", "infant-formulas"}),
    ("Candy & chocolate", {"confectioneries", "candies", "chocolates", "chocolate-candies", "chewing-gum",
                           "gummi-candies", "lollipops", "bonbons"}),
    ("Beverages", {"beverages", "waters", "sodas", "juices", "fruit-juices", "teas", "coffees",
                   "energy-drinks", "carbonated-drinks", "sports-drinks", "plant-based-beverages"}),
    ("Snacks", {"snacks", "salty-snacks", "sweet-snacks", "chips-and-fries", "crackers", "biscuits-and-cakes",
                "cookies", "popcorn", "nuts", "bars", "cereal-bars", "protein-bars", "appetizers"}),
    ("Breakfast & cereal", {"breakfasts", "breakfast-cereals", "cereals-and-their-products", "granolas", "oatmeals"}),
    ("Dairy & chilled", {"dairies", "milks", "yogurts", "cheeses", "fermented-milk-products", "desserts"}),
]
DEFAULT_AISLE = "Grocery & pantry"
BEAUTY_AISLE = "Personal care & beauty"

# Rough shelf mix of a pharmacy front-of-store; the remainder is filled at random.
GALLERY_MIX = {
    BEAUTY_AISLE: 0.22, "Vitamins & supplements": 0.12, "Snacks": 0.16,
    "Candy & chocolate": 0.12, "Beverages": 0.14, "Breakfast & cereal": 0.06,
}


def folder(code: str) -> str:
    """Barcode -> image directory on the OFF image server (3/3/3/rest split)."""
    code = str(code)
    if len(code) <= 8:
        return code
    code = code.zfill(13)
    return f"{code[:3]}/{code[3:6]}/{code[6:9]}/{code[9:]}"


def image_url(source: str, code: str, filename: str) -> str:
    return f"https://images.{HOSTS[source]}/images/products/{folder(code)}/{filename}"


def pick_name(names) -> str:
    if names is None:
        return ""
    by_lang = {n["lang"]: (n["text"] or "").strip() for n in names}
    for lang in ("en", "main"):
        if by_lang.get(lang):
            return by_lang[lang]
    return next((t for t in by_lang.values() if t), "")


def aisle_of(source: str, tags) -> str:
    if source == "beauty":
        return BEAUTY_AISLE
    tagset = {t.split(":", 1)[-1] for t in (tags if tags is not None else [])}
    for name, keys in AISLES:
        if tagset & keys:
            return name
    return DEFAULT_AISLE


def parse_images(images, lang: str):
    """-> (gallery_front, query_front | None). Each is dict(key, imgid, rev)."""
    fronts = [i for i in images if i["key"].startswith("front") and i["imgid"] is not None
              and i["rev"] is not None and min(i["w"] or 0, i["h"] or 0) >= MIN_SIDE]
    if not fronts:
        return None, None
    raw_ok = {int(i["key"]) for i in images
              if i["key"].isdigit() and min(i["w"] or 0, i["h"] or 0) >= MIN_SIDE}
    order = {f"front_{lang}": 0, "front_en": 1}
    fronts.sort(key=lambda i: (order.get(i["key"], 2), i["key"]))
    gal = fronts[0]
    others = [i for i in fronts[1:] if i["imgid"] != gal["imgid"] and i["imgid"] in raw_ok]
    qry = max(others, key=lambda i: i["w"] * i["h"]) if others else None
    keep = lambda i: {"key": i["key"], "imgid": int(i["imgid"]), "rev": int(i["rev"])}  # noqa: E731
    return keep(gal), (keep(qry) if qry else None)


_local = threading.local()


def fetch(url: str, dst: Path) -> bool:
    """Download one image to dst (skip if cached). Returns True if a valid image is on disk."""
    if dst.exists() and dst.stat().st_size > 1024:
        return True
    sess = getattr(_local, "s", None)
    if sess is None:
        sess = _local.s = requests.Session()
        sess.headers.update(UA)
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=30)
            if r.status_code == 200:
                im = Image.open(io.BytesIO(r.content))
                im.verify()
                if min(im.size) < 120:
                    return False
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(r.content)
                return True
            if r.status_code in (403, 404):
                return False
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    return False


def fetch_all(jobs: list[tuple[str, Path]], workers: int, desc: str) -> list[bool]:
    with ThreadPoolExecutor(workers) as pool:
        return list(tqdm(pool.map(lambda j: fetch(*j), jobs), total=len(jobs), desc=desc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery-size", type=int, default=10_000)
    ap.add_argument("--max-queries", type=int, default=1_500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    frames = []
    for source in HOSTS:
        df = pd.read_parquet(config.DATA / "raw" / f"off_{source}_us.parquet")
        df["source"] = source
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("code")
    df["name"] = df.product_name.map(pick_name)
    df["brand"] = df.brands.fillna("").map(lambda b: b.split(",")[0].strip())
    df = df[(df.name.str.len() > 1) & ~df.name.str.contains(BLOCKLIST)].reset_index(drop=True)
    parsed = [parse_images(im, lang or "en") for im, lang in zip(df.images, df.lang)]
    df["gal"] = [p[0] for p in parsed]
    df["qry"] = [p[1] for p in parsed]
    df = df[df.gal.notna()].reset_index(drop=True)
    df["aisle"] = [aisle_of(s, t) for s, t in zip(df.source, df.categories_tags)]
    print(f"{len(df):,} usable products; {df.qry.notna().sum():,} have a second front photo")
    print(df.aisle.value_counts().to_string())

    # --- choose query products, then pad the gallery with distractors --------------
    q_pool = df.index[df.qry.notna()].to_numpy()
    q_idx = rng.choice(q_pool, size=min(len(q_pool), int(args.max_queries * 1.08)), replace=False)
    chosen = set(q_idx.tolist())
    rest = df.drop(index=list(chosen))
    for aisle, share in GALLERY_MIX.items():
        have = sum(df.aisle[list(chosen)] == aisle)
        want = max(0, int(share * args.gallery_size) - have)
        pool = rest.index[rest.aisle == aisle].to_numpy()
        take = rng.choice(pool, size=min(want, len(pool)), replace=False)
        chosen.update(take.tolist())
    pool = np.array([i for i in rest.index if i not in chosen])
    fill = int(args.gallery_size * 1.04) - len(chosen)
    if fill > 0:
        chosen.update(rng.choice(pool, size=min(fill, len(pool)), replace=False).tolist())
    sel = df.loc[sorted(chosen)].copy()
    sel["is_query"] = sel.index.isin(q_idx)

    # --- download ------------------------------------------------------------------
    cache = config.DATA / "images"
    sel["g_file"] = [f"{g['key']}.{g['rev']}.400.jpg" for g in sel.gal]
    sel["g_local"] = [cache / s / c / f for s, c, f in zip(sel.source, sel.code, sel.g_file)]
    ok = fetch_all([(image_url(s, c, f), p) for s, c, f, p in
                    zip(sel.source, sel.code, sel.g_file, sel.g_local)], args.workers, "gallery")
    sel = sel[ok].copy()

    q = sel[sel.is_query].copy()
    q["c_file"] = [f"{x['key']}.{x['rev']}.400.jpg" for x in q.qry]
    q["p_file"] = [f"{x['imgid']}.400.jpg" for x in q.qry]
    q["c_local"] = [cache / s / c / f for s, c, f in zip(q.source, q.code, q.c_file)]
    q["p_local"] = [cache / s / c / f for s, c, f in zip(q.source, q.code, q.p_file)]
    ok_c = fetch_all([(image_url(s, c, f), p) for s, c, f, p in
                      zip(q.source, q.code, q.c_file, q.c_local)], args.workers, "queries (clean)")
    ok_p = fetch_all([(image_url(s, c, f), p) for s, c, f, p in
                      zip(q.source, q.code, q.p_file, q.p_local)], args.workers, "queries (phone)")
    q = q[np.array(ok_c) & np.array(ok_p)].head(args.max_queries)

    # --- trim to size (always keep query products) and write artifacts --------------
    keep_q = sel[sel.code.isin(q.code)]
    others = sel[~sel.code.isin(q.code)]
    others = others.sample(n=min(len(others), args.gallery_size - len(keep_q)), random_state=args.seed)
    gal = pd.concat([keep_q, others]).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    gal["idx"] = np.arange(len(gal))

    img_root = config.ARTIFACTS / "images"
    for sub in ("gallery", "queries/clean", "queries/phone"):
        (img_root / sub).mkdir(parents=True, exist_ok=True)
    gal["image"] = [f"gallery/{i:05d}.jpg" for i in gal.idx]
    for src, rel in zip(gal.g_local, gal.image):
        (img_root / rel).write_bytes(Path(src).read_bytes())
    gal["product_url"] = [f"https://world.{HOSTS[s]}/product/{c}" for s, c in zip(gal.source, gal.code)]
    gal["image_url"] = [image_url(s, c, f) for s, c, f in zip(gal.source, gal.code, gal.g_file)]
    gal[["idx", "code", "name", "brand", "aisle", "source", "image", "product_url", "image_url"]].to_parquet(
        config.ARTIFACTS / "metadata.parquet", index=False)

    code_to_idx = dict(zip(gal.code, gal.idx))
    q = q.reset_index(drop=True)
    q["qid"] = np.arange(len(q))
    q["gallery_idx"] = q.code.map(code_to_idx)
    q["clean_image"] = [f"queries/clean/{i:04d}.jpg" for i in q.qid]
    q["phone_image"] = [f"queries/phone/{i:04d}.jpg" for i in q.qid]
    for src, rel in zip(q.c_local, q.clean_image):
        (img_root / rel).write_bytes(Path(src).read_bytes())
    for src, rel in zip(q.p_local, q.phone_image):
        (img_root / rel).write_bytes(Path(src).read_bytes())
    q["gallery_key"] = [g["key"] for g in q.gal]
    q["query_key"] = [x["key"] for x in q.qry]
    q[["qid", "code", "gallery_idx", "name", "brand", "aisle", "source", "clean_image", "phone_image",
       "gallery_key", "query_key"]].to_parquet(config.ARTIFACTS / "queries.parquet", index=False)

    print(f"\ngallery: {len(gal):,} products   queries: {len(q):,}")
    print(gal.aisle.value_counts().to_string())


if __name__ == "__main__":
    main()
