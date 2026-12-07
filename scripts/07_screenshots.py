"""Step 7 - capture README screenshots and a short demo GIF from the running app.

Start the app first (`python app.py`), then: python scripts/07_screenshots.py
Requires: pip install playwright && playwright install chromium
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--examples", nargs="+", default=None, help="images to upload (default: examples/*.jpg)")
    args = ap.parse_args()
    examples = [Path(p) for p in args.examples] if args.examples else sorted((config.ROOT / "examples").glob("*.jpg"))
    out = config.FIGURES
    out.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for scheme in ("light", "dark"):
            page = browser.new_page(viewport={"width": 1360, "height": 900}, device_scale_factor=1.5,
                                    color_scheme=scheme)
            page.goto(f"{args.url}/?__theme={scheme}", wait_until="networkidle")
            page.wait_for_selector(".rvs-hero")

            def shot(name: str | None = None, keep: bool = False) -> None:
                page.wait_for_timeout(700)
                png = page.screenshot(full_page=False)
                if name:
                    (out / f"{name}_{scheme}.png").write_bytes(png)
                if keep and scheme == "light":
                    import io
                    frames.append(Image.open(io.BytesIO(png)).convert("RGB"))

            shot(keep=True)
            for i, ex in enumerate(examples[:4]):
                page.locator("input[type=file]").first.set_input_files(str(ex))
                page.wait_for_selector(".rvs-card")
                page.wait_for_function(
                    "n => document.querySelectorAll('.rvs-card').length >= n && !document.querySelector('.rvs-empty')", arg=10)
                shot("app_search" if i == 0 else None, keep=True)
                if i == 0:
                    page.get_by_role("tab", name="Compare models").click()
                    page.get_by_role("button", name="Compare").click()
                    page.wait_for_selector(".rvs-cmp >> nth=2")
                    shot("app_compare", keep=True)
                    page.get_by_role("tab", name="Search").click()
                # clear the image before the next upload
                clear = page.get_by_label("Clear").first
                if clear.count():
                    clear.click()
                    page.wait_for_timeout(300)
            page.close()
        browser.close()

    if frames:
        small = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS) for f in frames]
        pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in small]
        pal[0].save(out / "demo.gif", save_all=True, append_images=pal[1:], duration=[1400] + [2200] * (len(pal) - 1),
                    loop=0, optimize=True)
    print("screenshots written to", out)


if __name__ == "__main__":
    main()
