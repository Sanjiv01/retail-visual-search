"""Step 0 - pull product + image metadata from the public Open Food Facts exports.

Open Food Facts (groceries, drinks, supplements) and Open Beauty Facts
(personal care) publish their full databases as parquet on the Hugging Face Hub.
We download the two files once and let DuckDB slice out the columns we need.
(Scanning them remotely works too, but the ~5k row groups of the food file blow
through the Hub's anonymous range-request quota.)

Output: data/raw/off_{food,beauty}_us.parquet - US products that have at least
one selected front-of-pack image.
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb
from huggingface_hub import hf_hub_download

REPO = "openfoodfacts/product-database"
OUT = Path("data/raw")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false;")
    for name in ("beauty", "food"):
        dst = OUT / f"off_{name}_us.parquet"
        if dst.exists():
            print(f"{dst} exists, skipping")
            continue
        src = hf_hub_download(REPO, f"{name}.parquet", repo_type="dataset", local_dir=OUT / "hub")
        t0 = time.time()
        con.execute(
            f"""
            COPY (
              SELECT code, lang, brands, product_name, categories_tags, countries_tags,
                     list_transform(images, lambda x: {{
                        'key': x.key, 'imgid': x.imgid, 'rev': x.rev,
                        'w': x.sizes."full".w, 'h': x.sizes."full".h}}) AS images
              FROM '{Path(src).as_posix()}'
              WHERE list_contains(countries_tags, 'en:united-states')
                AND len(list_filter(images, lambda x: x.key LIKE 'front%')) > 0
            ) TO '{dst.as_posix()}' (FORMAT parquet)
            """
        )
        n = con.execute(f"SELECT count(*) FROM '{dst.as_posix()}'").fetchone()[0]
        print(f"{name}: {n:,} products -> {dst}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
