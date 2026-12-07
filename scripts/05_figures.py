"""Step 5 - render every README figure from results/ (light and dark variants).

Charts follow one small system: models are always the same three colours, text is
always ink (never the series colour), bars are thin with a rounded data end, and
values are labelled directly so colour is never the only channel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import augment, config  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  models={"clip": "#257de0", "siglip": "#f47230", "dinov2": "#00b894"},
                  index={"Flat (exact)": "#6a4ce2", "HNSW": "#008a17", "IVF-PQ": "#ee7fac"},
                  seq=["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"], good="#0aac23", bad="#dc3c3d"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747",
                 models={"clip": "#338ced", "siglip": "#e76624", "dinov2": "#00a888"},
                 index={"Flat (exact)": "#9887ef", "HNSW": "#0aac23", "IVF-PQ": "#e24d8b"},
                 seq=["#111c2b", "#0e3d7e", "#1757ac", "#257de0", "#6aabf1"], good="#0aac23", bad="#eb6263"),
}
MODEL_ORDER = ["clip", "siglip", "dinov2"]
ROBUSTNESS_TITLE = "Off-centre crops and blur hurt every model; sideways photos break CLIP"
INDEX_ROWS = [("faiss-flat", "FAISS Flat (exact)"), ("faiss-hnsw", "FAISS HNSW"),
              ("pgvector-exact", "pgvector exact scan"), ("pgvector-hnsw", "pgvector HNSW")]
FONT = "Segoe UI"


def style(t: dict) -> None:
    plt.rcParams.update({
        "font.family": [FONT, "DejaVu Sans"], "font.size": 10.5,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"], "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.edgecolor": t["axis"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def save(fig, name: str, mode: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}_{mode}.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def column(ax, x: float, h: float, w: float, color: str, r_px: float = 4) -> None:
    """A column with a rounded top and a square foot on the baseline."""
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform((0, 0)), inv.transform((r_px, r_px))
    rx, ry = min(abs(x1 - x0), w / 2), min(abs(y1 - y0), h)
    left, right = x - w / 2, x + w / 2
    verts = [(left, 0), (left, h - ry), (left, h), (left + rx, h), (right - rx, h), (right, h),
             (right, h - ry), (right, 0), (left, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3,
             MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def titled(ax, title: str, subtitle: str, t: dict, pad: float = 12) -> None:
    """Chart title + subtitle, left-aligned to the figure, `pad` points above the axes."""
    kw = dict(xy=(0.0, 1.0), xycoords=("figure fraction", "axes fraction"), textcoords="offset points",
              ha="left", va="bottom", annotation_clip=False)
    ax.annotate(subtitle, xytext=(0, pad), fontsize=10.5, color=t["ink2"], **kw)
    ax.annotate(title, xytext=(0, pad + 19), fontsize=14.5, fontweight="semibold", color=t["ink"], **kw)


# --------------------------------------------------------------------------- charts
def fig_recall(metrics: dict, mode: str) -> None:
    t = THEMES[mode]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
    fig.subplots_adjust(left=0.0, right=1.0, wspace=0.08)
    for ax, k in zip(axes, (1, 5, 10)):
        ax.set_xlim(-0.6, 2.6), ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
        ax.xaxis.grid(False)
        ax.axhline(0, color=t["axis"], lw=1)
        for i, key in enumerate(MODEL_ORDER):
            m = metrics["models"][key]
            v = m["sets"]["phone"]["faiss-flat"][f"recall@{k}"]
            c = m["sets"]["clean"]["faiss-flat"][f"recall@{k}"]
            column(ax, i, v, 0.34, t["models"][key])
            ax.plot([i - 0.26, i + 0.26], [c, c], color=t["ink"], lw=1.6, zorder=4, solid_capstyle="round")
            ax.text(i, max(v, c) + 0.035, f"{v:.1%}", ha="center", va="bottom", fontsize=11.5, fontweight="semibold")
        ax.set_xticks(range(3), [metrics["models"][k_]["label"].replace(" ViT", "\nViT").replace(" 2 ", " 2\n")
                                 for k_ in MODEL_ORDER], fontsize=9.5)
        ax.set_title(f"Recall@{k}", pad=8)
    axes[2].plot([], [], color=t["ink"], lw=1.6, label="same photo after an editor cropped it to the pack")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.1), fontsize=9.5, handlelength=1.4, borderaxespad=0)
    titled(axes[0], f"{metrics['models'][_best(metrics)]['label']} finds the exact product most often",
           f"Share of {metrics['n_queries']:,} held-out phone photos whose product is in the top k of "
           f"{metrics['n_gallery']:,}. Exact search.", t, pad=34)
    save(fig, "recall", mode)


def _best(metrics: dict) -> str:
    return max(MODEL_ORDER, key=lambda k: metrics["models"][k]["sets"]["phone"]["faiss-flat"]["recall@1"])


def fig_latency(metrics: dict, mode: str) -> None:
    t = THEMES[mode]
    rows = [(n, l) for n, l in INDEX_ROWS if n in metrics["models"][MODEL_ORDER[0]]["sets"]["phone"]]
    fig, ax = plt.subplots(figsize=(10.5, 0.62 * len(rows) + 1.25))
    fig.subplots_adjust(left=0.17, right=1.0)
    ax.set_xscale("log")
    offs = {"clip": 0.2, "siglip": 0.0, "dinov2": -0.2}
    for r, (name, _) in enumerate(rows):
        y = len(rows) - 1 - r
        for key in MODEL_ORDER:
            m = metrics["models"][key]["sets"]["phone"][name]
            yy = y + offs[key]
            ax.plot([m["latency_ms_p50"], m["latency_ms_p95"]], [yy, yy], color=t["models"][key], lw=2,
                    solid_capstyle="round", zorder=3)
            ax.plot(m["latency_ms_p50"], yy, "o", ms=8.5, color=t["models"][key], mec=t["surface"], mew=2, zorder=4)
        med = np.median([metrics["models"][k]["sets"]["phone"][name]["latency_ms_p50"] for k in MODEL_ORDER])
        ax.text(1.0, y, f"{med:.2f} ms", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=11, fontweight="semibold")
    ax.set_yticks(range(len(rows)), [l for _, l in reversed(rows)], fontsize=10.5, color=t["ink"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.yaxis.grid(False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 6)
    ax.set_xlabel("search latency per query, ms (log scale) · dot = median, line reaches p95")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=t["models"][k],
                          label=f"{metrics['models'][k]['label']} · {metrics['models'][k]['dim']}-d") for k in MODEL_ORDER]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=9.5,
              handletextpad=0.2, columnspacing=1.4)
    titled(ax, "At 10k products only the Postgres sequential scan is slow",
           f"One query at a time over {metrics['n_gallery']:,} vectors. Right-hand figure is the median across models.",
           t, pad=36)
    save(fig, "latency", mode)


def fig_robustness(rob: pd.DataFrame, metrics: dict, mode: str) -> None:
    t = THEMES[mode]
    order = ["none"] + list(augment.CORRUPTIONS)
    labels = dict(zip(rob.corruption, rob.corruption_label))
    grid = np.array([[rob[(rob.model == m) & (rob.corruption == c)]["recall@1"].iloc[0] for m in MODEL_ORDER]
                     for c in order])
    cmap = LinearSegmentedColormap.from_list("seq", t["seq"])
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(order) + 0.9))
    fig.subplots_adjust(left=0.27, right=1.0)
    vmin, vmax = max(0.0, grid.min() - 0.08), grid.max()
    ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(order)):
        for j in range(3):
            v, base = grid[i, j], grid[0, j]
            r_, g_, b_, _ = cmap((v - vmin) / (vmax - vmin))
            ink = "#0b0b0b" if 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_ > 0.5 else "#ffffff"
            txt = f"{v:.1%}" if i == 0 else f"{v:.1%}  ({(v - base) * 100:+.0f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10.5, color=ink,
                    fontweight="semibold" if i == 0 else "normal")
    ax.set_xticks(range(3), [metrics["models"][k]["label"] for k in MODEL_ORDER], fontsize=10.5, color=t["ink"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [labels[c] for c in order], fontsize=10.5, color=t["ink"])
    ax.set_xticks(np.arange(-0.5, 3), minor=True), ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color=t["surface"], linewidth=2)
    ax.tick_params(which="minor", length=0)
    titled(ax, ROBUSTNESS_TITLE,
           "Recall@1 on phone photos after each corruption (change in points vs. the photo as shot).", t, pad=34)
    save(fig, "robustness", mode)


def fig_scale(scale: dict, mode: str) -> None:
    t = THEMES[mode]
    sizes = sorted(int(s) for s in scale["sizes"])
    names = list(scale["sizes"][str(sizes[0])])
    wide = max(scale["sizes"][str(sizes[0])]["HNSW"]["ef_sweep"], key=int)       # widest efSearch tried
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    fig.subplots_adjust(left=0.0, right=1.0, wspace=0.62)
    panels = [("p50_ms", "Median search latency, ms", True), ("recall@10", "True product in top 10", False),
              ("memory_mb", "Index memory, MB", True)]

    def fmt(field, v):
        return f"{v:.0%}" if field == "recall@10" else (f"{v:,.0f}" if v >= 10 else f"{v:.2g}")

    for ax, (field, title, logy) in zip(axes, panels):
        ends = []
        for name in names:
            ys = [scale["sizes"][str(n)][name][field] for n in sizes]
            label = name if name != "HNSW" else f"HNSW ef={config.HNSW_EF_SEARCH}"
            ax.plot(sizes, ys, "-o", color=t["index"][name], lw=2, ms=7.5, mec=t["surface"], mew=1.8, zorder=3,
                    solid_capstyle="round", label=label)
            ends.append([ys[-1], f"{label if field != 'memory_mb' else name}  {fmt(field, ys[-1])}"])
        if field != "memory_mb":      # same graph, wider search: hollow markers, same colour
            ys = [scale["sizes"][str(n)]["HNSW"]["ef_sweep"][wide][field] for n in sizes]
            ax.plot(sizes, ys, "-o", color=t["index"]["HNSW"], lw=2, ms=7.5, mfc=t["surface"],
                    mec=t["index"]["HNSW"], mew=1.8, zorder=3, label=f"HNSW ef={wide}")
            ends.append([ys[-1], f"HNSW ef={wide}  {fmt(field, ys[-1])}"])
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            ax.set_ylim(0.7, 0.96)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        # end labels: spread vertically (in display space) so near-equal endpoints do not collide
        ax.set_xticks(sizes, ["10k", "100k", "1M"][: len(sizes)])
        ax.minorticks_off()
        ax.set_xlim(sizes[0] * 0.7, sizes[-1] * 1.4)
        ys_disp = [ax.transData.transform((sizes[-1], e[0]))[1] for e in ends]
        order = np.argsort(ys_disp)
        placed, min_gap = [], 13 * fig.dpi / 72
        for i in order:
            y = ys_disp[i] if not placed else max(ys_disp[i], placed[-1] + min_gap)
            placed.append(y)
            ax.annotate(ends[i][1], xy=(sizes[-1], ends[i][0]), xytext=(9, (y - ys_disp[i]) * 72 / fig.dpi),
                        textcoords="offset points", va="center", fontsize=9.5, color=t["ink"], annotation_clip=False)
        ax.xaxis.grid(False)
        ax.set_title(title, pad=8)
        ax.set_xlabel("vectors in index")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncols=4, fontsize=9.5, columnspacing=1.4,
                   handletextpad=0.4, borderaxespad=0)
    titled(axes[0], "At a million vectors exact search is slow, and HNSW needs a wider search to stay accurate",
           f"Real {config.MODELS[scale['model']].label} embeddings padded with jittered look-alikes "
           "(synthetic beyond 10k). One query at a time.", t, pad=58)
    save(fig, "scale", mode)


def fig_dataset(mode: str) -> None:
    t = THEMES[mode]
    gal = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    counts = gal.aisle.value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(counts) + 0.6))
    fig.subplots_adjust(left=0.3, right=0.98)
    ax.barh(counts.index, counts.values, height=0.52, color=t["models"]["clip"], zorder=3)
    for y, v in enumerate(counts.values):
        ax.text(v + counts.max() * 0.012, y, f"{v:,}", va="center", fontsize=10)
    ax.set_xlim(0, counts.max() * 1.12)
    ax.yaxis.grid(False), ax.xaxis.grid(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=10.5, labelcolor=t["ink"])
    titled(ax, f"{len(gal):,} products across the front-of-store aisles", "Gallery products by aisle.", t, pad=10)
    save(fig, "dataset", mode)


def fig_pipeline(metrics: dict, mode: str) -> None:
    """The two paths through the system: building the index offline, answering a query online."""
    from matplotlib.patches import FancyBboxPatch

    t = THEMES[mode]
    models = metrics["models"].values()
    cpu = [m["embed_latency_ms"]["cpu"]["p50"] for m in models]
    gpu = [m["embed_latency_ms"]["gpu"]["p50"] for m in models]
    lat = [m["sets"]["phone"][b]["latency_ms_p50"] for m in models for b in ("faiss-flat", "faiss-hnsw", "pgvector-hnsw")]
    n = next(iter(models))["sets"]["phone"]["faiss-flat"].get("n_gallery", 10_000)

    fig, ax = plt.subplots(figsize=(11, 4.85))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 100), ax.set_ylim(0, 44), ax.set_aspect("equal"), ax.axis("off")
    accent, tint = t["models"]["clip"], t["seq"][0]

    def box(x, y, w, h, title, sub="", fill=None, edge=None):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.1",
                                    facecolor=fill or t["surface"], edgecolor=edge or t["axis"], linewidth=1.1, zorder=2))
        lines = sub.count(chr(10)) + 1 if sub else 0
        ax.text(x, y + (1.0 + 0.75 * (lines - 1) if sub else 0), title, ha="center", va="center", fontsize=10.5,
                fontweight="semibold", color=t["ink"], zorder=3)
        if sub:
            ax.text(x, y - 1.05, sub, ha="center", va="center", fontsize=8.8, color=t["ink2"], linespacing=1.35, zorder=3)

    def arrow(x0, y0, x1, y1, dashed=False):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=t["ink2"], lw=1.2, shrinkA=0, shrinkB=0,
                                    linestyle=(0, (4, 3)) if dashed else "solid"))

    c1, c2, c3, c4, c5, w = 9.5, 30, 50.5, 71.5, 91.5, 17
    top, bot = 30.5, 7
    ax.text(1, 42.6, "OFFLINE  ·  BUILD THE INDEX", fontsize=9, fontweight="semibold", color=t["ink2"], va="center")
    box(c1, top, w, 10, "Product images", f"{n:,} front-of-pack photos\nOpen Food Facts +\nOpen Beauty Facts")
    box(c2, top, w, 10, "Vision encoder", "CLIP · SigLIP 2 · DINOv2\nGPU, batches of 64", fill=tint, edge=accent)
    box(c3, top, w, 10, "Unit-length vectors", "float32, L2-normalised\none .npy per model")
    for y, (name, sub) in zip((38, 30.5, 23), (("FAISS Flat", "exact"), ("FAISS HNSW", "M=32, efSearch=64"),
                                               ("pgvector HNSW", "Postgres 17, m=16"))):
        box(c4, y, w, 6, name, sub)
        arrow(c3 + w / 2, top, c4 - w / 2, y)
    arrow(c1 + w / 2, top, c2 - w / 2, top), arrow(c2 + w / 2, top, c3 - w / 2, top)

    ax.text(1, 14.6, "ONLINE  ·  ANSWER A QUERY", fontsize=9, fontweight="semibold", color=t["ink2"], va="center")
    box(c1, bot, w, 8, "Uploaded photo", "phone, webcam or file")
    box(c2, bot, w, 8, "Same encoder", f"{min(cpu):.0f}-{max(cpu):.0f} ms CPU · {min(gpu):.0f}-{max(gpu):.0f} ms GPU",
        fill=tint, edge=accent)
    box(c3, bot, w, 8, "Query vector", "512-d or 768-d")
    box(c4, bot, w, 8, "Top 10 by cosine", f"{min(lat):.1f}-{max(lat):.0f} ms", fill=tint, edge=accent)
    box(c5, bot, 15, 8, "Ranked products", "score + latency")
    for a, b in ((c1, c2), (c2, c3), (c3, c4)):
        arrow(a + w / 2, bot, b - w / 2, bot)
    arrow(c4 + w / 2, bot, c5 - 7.5, bot)
    ax.add_patch(FancyBboxPatch((c4 - w / 2 - 1.3, 18.7), w + 2.6, 23.6, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor="none", edgecolor=t["axis"], linewidth=0.9, linestyle=(0, (4, 3)), zorder=1))
    arrow(c4, 18.7, c4, bot + 4, dashed=True)
    ax.text(c4 + 1.2, 14.9, "one backend searched per query", fontsize=8.8, color=t["ink2"], va="center")
    save(fig, "pipeline", mode)


# --------------------------------------------------------------------------- image grids
def font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tile(path: Path, size: int, border: str | None = None, pad_color: str = "#ffffff") -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.contain(im.convert("RGB"), (size - 12, size - 12))
    out = Image.new("RGB", (size, size), pad_color)
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    if border:
        ImageDraw.Draw(out).rectangle([0, 0, size - 1, size - 1], outline=border, width=6)
    return out


def clip_text(draw, text: str, fnt, width: int) -> str:
    if draw.textlength(text, font=fnt) <= width:
        return text
    while text and draw.textlength(text + "…", font=fnt) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def fig_examples(mode: str, model: str, qids: list[int], name: str, title: str, notes: dict[int, str] | None = None,
                 n_res: int = 5) -> None:
    """Rows of: query photo | top results (correct one outlined green) [| note]."""
    t = THEMES[mode]
    gal = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    qs = pd.read_parquet(config.ARTIFACTS / "queries.parquet").set_index("qid")
    G, Q = np.load(config.emb_path(model, "gallery")), np.load(config.emb_path(model, "q_phone"))
    root = config.ARTIFACTS / "images"
    S, gap, cap_h, head = 190, 14, 46, 74
    note_w = 330 if notes else 0
    W = S + 34 + n_res * (S + gap) + note_w + 20 + ((S + 48) if notes else 0)
    H = head + len(qids) * (S + cap_h + 18) + 6
    img = Image.new("RGB", (W, H), t["surface"])
    d = ImageDraw.Draw(img)
    d.text((0, 0), title, font=font(26, True), fill=t["ink"])
    d.text((0, 40), "QUERY (phone photo)", font=font(14, True), fill=t["ink2"])
    d.text((S + 34, 40), f"TOP {n_res} FROM {config.MODELS[model].label.upper()}   ·   green = the same product",
           font=font(14, True), fill=t["ink2"])
    if notes:
        d.text((S + 34 + n_res * (S + gap) + 26, 40), "SHOULD HAVE BEEN", font=font(14, True), fill=t["ink2"])
        d.text((S + 34 + n_res * (S + gap) + S + 48, 40), "WHY", font=font(14, True), fill=t["ink2"])
    y = head
    for qid in qids:
        q = qs.loc[qid]
        sims = Q[qid] @ G.T
        top = np.argsort(-sims)[:n_res]
        rank = int((sims > sims[q.gallery_idx]).sum()) + 1
        img.paste(tile(root / q.phone_image, S), (0, y))
        d.rectangle([0, y, S - 1, y + S - 1], outline=t["axis"], width=1)
        d.text((0, y + S + 5), clip_text(d, q["name"], font(13), S), font=font(13), fill=t["ink"])
        d.text((0, y + S + 23), f"true match ranked #{rank}", font=font(12), fill=t["ink2"])
        d.text((S + 9, y + S // 2 - 12), "→", font=font(20), fill=t["ink2"])
        for j, gi in enumerate(top):
            x = S + 34 + j * (S + gap)
            hit = int(gi) == int(q.gallery_idx)
            g = gal.iloc[int(gi)]
            img.paste(tile(root / g.image, S, border=t["good"] if hit else None), (x, y))
            if not hit:
                d.rectangle([x, y, x + S - 1, y + S - 1], outline=t["axis"], width=1)
            d.text((x, y + S + 5), f"{sims[gi]:.3f}", font=font(13, True), fill=t["ink"])
            d.text((x + 46, y + S + 5), clip_text(d, g["name"], font(13), S - 48), font=font(13), fill=t["ink"])
            d.text((x, y + S + 23), clip_text(d, g.brand or g.aisle, font(12), S), font=font(12), fill=t["ink2"])
        if notes:
            x = S + 34 + n_res * (S + gap) + 26
            g = gal.iloc[int(q.gallery_idx)]
            img.paste(tile(root / g.image, S, border=t["good"]), (x, y))
            d.text((x, y + S + 5), f"{sims[q.gallery_idx]:.3f}", font=font(13, True), fill=t["ink"])
            d.text((x + 46, y + S + 5), f"correct answer, ranked #{rank}", font=font(13), fill=t["ink"])
            x += S + 22
            words, line, yy = notes[qid].split(), "", y + 6
            for w in words:
                if d.textlength(line + " " + w, font=font(15)) > note_w - 16:
                    d.text((x, yy), line, font=font(15), fill=t["ink"]); yy += 22; line = w
                else:
                    line = (line + " " + w).strip()
            d.text((x, yy), line, font=font(15), fill=t["ink"])
        y += S + cap_h + 18
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    img.save(config.FIGURES / f"{name}_{mode}.png", optimize=True)


def fig_corruptions(mode: str, qid: int) -> None:
    t = THEMES[mode]
    qs = pd.read_parquet(config.ARTIFACTS / "queries.parquet").set_index("qid")
    with Image.open(config.ARTIFACTS / "images" / qs.loc[qid].phone_image) as im:
        src = im.convert("RGB")
    items = [("As shot", src)] + [(label, augment.apply(n, src, seed=qid)) for n, (label, _) in augment.CORRUPTIONS.items()]
    S, gap = 168, 10
    img = Image.new("RGB", (len(items) * (S + gap) - gap, S + 30), t["surface"])
    d = ImageDraw.Draw(img)
    for i, (label, im) in enumerate(items):
        x = i * (S + gap)
        im = ImageOps.contain(im, (S, S))
        cell = Image.new("RGB", (S, S), "#ffffff" if mode == "light" else "#161b22")
        cell.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
        img.paste(cell, (x, 0))
        d.text((x, S + 7), label, font=font(13, True), fill=t["ink"])
    img.save(config.FIGURES / f"corruptions_{mode}.png", optimize=True)


def banner() -> None:
    """README hero: a wall of gallery thumbnails behind the title."""
    gal = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    rng = np.random.default_rng(3)
    cols, rows, S = 16, 4, 120
    W, H = cols * S, rows * S
    img = Image.new("RGB", (W, H), "#ffffff")
    picks = rng.choice(len(gal), cols * rows, replace=False)
    for n, gi in enumerate(picks):
        img.paste(tile(config.ARTIFACTS / "images" / gal.image.iloc[int(gi)], S), ((n % cols) * S, (n // cols) * S))
    shade = Image.new("RGB", (W, H), "#0b1220")
    ramp = np.clip((0.72 - np.linspace(0, 1, W)) / 0.5, 0, 1) * 0.86 + 0.14       # opaque left -> light veil right
    mask = Image.fromarray(np.tile((ramp * 255).astype(np.uint8), (H, 1)), "L")
    img = Image.composite(shade, img, mask)
    d = ImageDraw.Draw(img)
    d.text((56, 120), "Retail Visual Search", font=font(76, True), fill="#ffffff")
    d.text((60, 222), "Photo in, ten most similar products out.", font=font(34), fill="#e6edf3")
    d.text((60, 284), "CLIP · SigLIP 2 · DINOv2   →   FAISS Flat · FAISS HNSW · pgvector", font=font(26), fill="#9fb4c8")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    img.save(config.FIGURES / "banner.png", optimize=True)


def main() -> None:
    metrics = json.loads((config.RESULTS / "metrics.json").read_text())
    rob = pd.read_csv(config.RESULTS / "robustness.csv")
    scale_p = config.RESULTS / "scale.json"
    picks_p = config.RESULTS / "example_picks.json"
    picks = json.loads(picks_p.read_text()) if picks_p.exists() else None
    for mode in ("light", "dark"):
        style(THEMES[mode])
        fig_recall(metrics, mode)
        fig_latency(metrics, mode)
        fig_robustness(rob, metrics, mode)
        fig_dataset(mode)
        fig_pipeline(metrics, mode)
        if scale_p.exists():
            fig_scale(json.loads(scale_p.read_text()), mode)
        if picks:
            fig_examples(mode, picks["model"], picks["hits"], "examples", "What a good result looks like")
            fig_examples(mode, picks["model"], [int(k) for k in picks["failures"]], "failures",
                         "Where it goes wrong", notes={int(k): v for k, v in picks["failures"].items()}, n_res=3)
            fig_corruptions(mode, picks["corruption_demo"])
    banner()
    print("figures written to", config.FIGURES)


if __name__ == "__main__":
    main()
