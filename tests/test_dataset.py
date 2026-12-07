import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("build", Path(__file__).parent.parent / "scripts" / "01_build_dataset.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_barcode_folder_layout():
    assert build.folder("3017620422003") == "301/762/042/2003"
    assert build.folder("76970853861") == "007/697/085/3861"      # 11 digits are zero-padded to 13
    assert build.folder("20415") == "20415"                        # short codes are used as-is


def test_query_photo_must_differ_from_gallery_photo():
    img = lambda key, imgid=None, rev=None: {"key": key, "imgid": imgid, "rev": rev, "w": 1200, "h": 900}  # noqa: E731
    same = [img("1"), img("front_en", 1, 4), img("front_fr", 1, 5)]
    assert build.parse_images(same, "en")[1] is None               # two crops of one photo: no query
    two = [img("1"), img("7"), img("front_en", 7, 9), img("front_fr", 1, 3)]
    gal, qry = build.parse_images(two, "en")
    assert (gal["key"], gal["imgid"]) == ("front_en", 7)
    assert (qry["key"], qry["imgid"]) == ("front_fr", 1)


def test_aisle_mapping():
    assert build.aisle_of("beauty", None) == "Personal care & beauty"
    assert build.aisle_of("food", ["en:dietary-supplements", "en:vitamins"]) == "Vitamins & supplements"
    assert build.aisle_of("food", ["en:plant-based-foods-and-beverages"]) == "Grocery & pantry"
