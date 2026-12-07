"""Render the README result tables from results/*.json -> results/tables.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402

INDEX_LABEL = {"faiss-flat": "FAISS Flat (exact)", "faiss-hnsw": "FAISS HNSW",
               "pgvector-exact": "pgvector exact scan", "pgvector-hnsw": "pgvector HNSW"}


def main() -> None:
    m = json.loads((config.RESULTS / "metrics.json").read_text())
    build = json.loads((config.RESULTS / "index_build.json").read_text())
    thr = json.loads((config.RESULTS / "embed_throughput.json").read_text())
    out = []

    out += ["### Models (phone-photo queries, exact search)", "",
            "| Model | Dim | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Embed, CPU | Embed, GPU | Bulk embed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, mm in m["models"].items():
        r = mm["sets"]["phone"]["faiss-flat"]
        e = mm["embed_latency_ms"]
        out.append(f"| {mm['label']} | {mm['dim']} | **{r['recall@1']:.1%}** ± {r['recall@1_ci'] * 100:.1f} | "
                   f"{r['recall@5']:.1%} | {r['recall@10']:.1%} | {r['mrr@10']:.3f} | {e['cpu']['p50']:.0f} ms | "
                   f"{e['gpu']['p50']:.0f} ms | {thr['models'][key]['gallery_images_per_sec']:.0f} img/s |")

    out += ["", "### Models x indexes (phone-photo queries)", "",
            "| Model | Index | Recall@1 | Recall@10 | Top-10 agreement with exact | Search p50 | Search p95 | Query end-to-end, CPU | Build | Size |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, mm in m["models"].items():
        for name, r in mm["sets"]["phone"].items():
            b = build[key].get(name) or build[key].get("pgvector-hnsw", {})
            if name.startswith("pgvector"):
                size = f"{b['table_mb']:.0f} MB table" + (f" + {b['index_mb']:.0f} MB index" if name.endswith("hnsw") else "")
                bt = f"{b['build_seconds']:.1f} s" if name.endswith("hnsw") else "(same table)"
            else:
                size, bt = f"{b['size_mb']:.0f} MB", f"{b['build_seconds']:.2f} s"
            out.append(f"| {mm['label']} | {INDEX_LABEL[name]} | {r['recall@1']:.1%} | {r['recall@10']:.1%} | "
                       f"{r.get('ann_recall@10_vs_exact', 1.0):.1%} | {r['latency_ms_p50']:.2f} ms | "
                       f"{r['latency_ms_p95']:.2f} ms | {mm['embed_latency_ms']['cpu']['p50'] + r['latency_ms_p50']:.0f} ms | {bt} | {size} |")

    out += ["", "### Clean crop vs raw phone photo (exact search)", "",
            "| Model | Recall@1 cropped | Recall@1 phone | Recall@10 cropped | Recall@10 phone |", "|---|---:|---:|---:|---:|"]
    for mm in m["models"].values():
        c, p = mm["sets"]["clean"]["faiss-flat"], mm["sets"]["phone"]["faiss-flat"]
        out.append(f"| {mm['label']} | {c['recall@1']:.1%} | {p['recall@1']:.1%} | {c['recall@10']:.1%} | {p['recall@10']:.1%} |")

    scale_p = config.RESULTS / "scale.json"
    if scale_p.exists():
        s = json.loads(scale_p.read_text())
        out += ["", f"### Scale benchmark ({s['model']}, synthetic beyond 10k)", "",
                "| Vectors | Index | True product in top 10 | Agreement with exact | Search p50 | Build | Memory |",
                "|---:|---|---:|---:|---:|---:|---:|"]
        for n, row in s["sizes"].items():
            for name, r in row.items():
                out.append(f"| {int(n):,} | {name} | {r['recall@10']:.1%} | {r['overlap@10']:.1%} | {r['p50_ms']:.2f} ms | "
                           f"{r['build_s']:.1f} s | {r['memory_mb']:,.0f} MB |")
    (config.RESULTS / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    # keep the README's full index table in sync with the results
    readme = config.ROOT / "README.md"
    start, end = "<!-- TABLE:INDEXES:START -->", "<!-- TABLE:INDEXES:END -->"
    text = readme.read_text(encoding="utf-8")
    if start in text and end in text:
        i0 = out.index("### Models x indexes (phone-photo queries)") + 2
        table = "\n".join(out[i0:out.index("", i0)])
        text = text[: text.index(start) + len(start)] + "\n" + table + "\n" + text[text.index(end):]
        readme.write_text(text, encoding="utf-8")
    print(f"wrote {config.RESULTS / 'tables.md'}")


if __name__ == "__main__":
    main()
