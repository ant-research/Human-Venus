"""Prepare Individua inputs from user-downloaded source datasets."""
import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import threading

import subprocess
import tempfile
from PIL import Image, ImageDraw, ImageFont, ImageOps

def font(size, mode):
    if mode == "pillow-default":
        return ImageFont.load_default()
    raise ValueError("Unknown frozen font mode: " + mode)

def charades(recipe, source, target, ffmpeg):
    panels = []
    with tempfile.TemporaryDirectory(prefix="individua-frames-") as tmp:
        for i, f in enumerate(recipe["frames"]):
            raw = Path(tmp) / (str(i) + ".png")
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-ss", "%.6f" % f["seek_seconds"],
                 "-threads", "1", "-i", str(source(f["source"])),
                 "-frames:v", "1", "-threads", "1", str(raw)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
            with Image.open(raw) as im:
                raw_rgb = im.convert("RGB")
            if list(raw_rgb.size) != f["source_size"]:
                raise ValueError("Source frame dimensions changed")
            im = Image.new("RGB", (raw_rgb.width, raw_rgb.height + 30), "white")
            im.paste(raw_rgb, (0, 30))
            draw = ImageDraw.Draw(im)
            ft = font(10, recipe["font"])
            draw.text((8, 8), "Panel %s | %.2f s" % (f["panel"], f["seek_seconds"]),
                      fill="black", font=ft)
            x1, y1, x2, y2 = f["person_box"]
            y1 += 30
            y2 += 30
            draw.rectangle((x1, y1, x2, y2), outline=(255, 32, 32), width=4)
            tag_y = max(30, y1 - 18) if y1 >= 48 else min(im.height - 18, y2)
            draw.rectangle((x1, tag_y, x1 + 27, tag_y + 17), fill=(220, 0, 0))
            draw.text((x1 + 3, tag_y + 2), "P1", fill="white", font=ft)
            if f["object_box"]:
                x1, y1, x2, y2 = f["object_box"]
                y1 += 30
                y2 += 30
                draw.rectangle((x1, y1, x2, y2), outline=(0, 205, 235), width=4)
                tag_y = max(30, y1 - 18) if y1 >= 48 else min(im.height - 18, y2)
                draw.rectangle((x1, tag_y, x1 + 27, tag_y + 17), fill=(0, 170, 210))
                draw.text((x1 + 3, tag_y + 2), "O1", fill="black", font=ft)
            panels.append(im)
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    w, h = max(p.width for p in panels), max(p.height for p in panels)
    canvas = Image.new("RGB", (cols * w, rows * h), (238, 238, 238))
    for i, im in enumerate(panels):
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    canvas.save(target, format="PNG")

def observation_sheet(recipe, source, target):
    detail = recipe["renderer"] == "mevid_pair"
    cw, ch = 230, 330
    obs = recipe["observations"]
    canvas = Image.new("RGB", ((4 if detail else 3) * cw, len(obs) * ch), (238, 238, 238))
    draw = ImageDraw.Draw(canvas)
    ft = font(20, recipe["font"])
    for row, ob in enumerate(obs):
        for col, sid in enumerate(ob["frames"]):
            with Image.open(source(sid)) as im:
                tile = ImageOps.contain(im.convert("RGB"), (cw - 12, ch - 50), Image.Resampling.LANCZOS)
            x = col * cw + (cw - tile.width) // 2
            y = row * ch + 42 + (ch - 50 - tile.height) // 2
            canvas.paste(tile, (x, y))
            draw.rectangle((col * cw, row * ch, (col + 1) * cw - 1, (row + 1) * ch - 1),
                           outline=(70, 70, 70), width=2)
        if detail:
            inset = ob["detail"]
            with Image.open(source(inset["source"])) as im:
                crop = im.convert("RGB").crop(inset["box"])
            tile = ImageOps.contain(crop, (cw - 12, ch - 70), Image.Resampling.LANCZOS)
            canvas.paste(tile, (3 * cw + (cw - tile.width) // 2,
                                row * ch + 56 + (ch - 70 - tile.height) // 2))
            draw.rectangle((3 * cw, row * ch, 4 * cw - 1, (row + 1) * ch - 1),
                           outline=(70, 70, 70), width=2)
            draw.text((3 * cw + 8, row * ch + 8), "Identity detail", fill="black", font=ft)
        draw.text((8, row * ch + 8), ob["label"], fill="black", font=ft)
    canvas.save(target, format="JPEG", quality=93, subsampling=0)

def mini_track(frames, source):
    w, h = 340, 250
    im = Image.new("RGB", (w, h), "white")
    iw = w // 3
    for i, sid in enumerate(frames):
        with Image.open(source(sid)) as src:
            tile = ImageOps.contain(src.convert("RGB"), (iw - 8, h - 8), Image.Resampling.LANCZOS)
        im.paste(tile, (i * iw + (iw - tile.width) // 2, (h - tile.height) // 2))
    return im

def sequence_sheet(recipe, source, target):
    cw, ch, lh = 340, 250, 42
    canvas = Image.new("RGB", (cw * 3, len(recipe["timepoints"]) * (ch + lh)), (235, 235, 235))
    draw = ImageDraw.Draw(canvas)
    ft = font(21, recipe["font"])
    anchor = mini_track(recipe["anchor"], source)
    for ti, candidates in enumerate(recipe["timepoints"]):
        y = ti * (ch + lh)
        proposal = recipe["proposed_path"][ti]
        canvas.paste(anchor, (0, y + lh))
        draw.rectangle((0, y, cw - 1, y + ch + lh - 1), outline=(40, 85, 150), width=3)
        draw.text((8, y + 9), "T%d  ANCHOR   PROPOSED: %s" % (ti + 1, proposal),
                  fill=(135, 45, 0) if proposal == "Absent" else (20, 55, 115), font=ft)
        for pi, frames in enumerate(candidates):
            x = (pi + 1) * cw
            canvas.paste(mini_track(frames, source), (x, y + lh))
            selected = proposal == "P%d" % (pi + 1)
            draw.rectangle((x, y, x + cw - 1, y + ch + lh - 1),
                           outline=(0, 190, 55) if selected else (65, 65, 65), width=10 if selected else 2)
            label = "T%d  P%d" % (ti + 1, pi + 1) + ("   SELECTED" if selected else "")
            draw.text((x + 10, y + 9), label, fill=(0, 110, 35) if selected else "black", font=ft)
    canvas.save(target, format="JPEG", quality=94, subsampling=0)

def render(recipe, source, target, ffmpeg):
    kind = recipe["renderer"]
    if kind == "charades_sheet":
        charades(recipe, source, target, ffmpeg)
    elif kind in ("mevid_match", "mevid_pair"):
        observation_sheet(recipe, source, target)
    elif kind == "mevid_sequence":
        sequence_sheet(recipe, source, target)
    else:
        raise ValueError("Unknown renderer: " + kind)

def verify(root, entries, strict_bytes=False):
    errors, counts, seen = [], {}, set()
    for e in entries:
        name = e["package_path"]
        if name in seen:
            raise ValueError("Duplicate media index entry")
        seen.add(name)
        try:
            result = verify_one(within(root, name), e, strict_bytes=strict_bytes)
            if result:
                counts[result] = counts.get(result, 0) + 1
            else:
                errors.append({"path": name, "error": "missing_or_different_content"})
        except Exception as exc:
            errors.append({"path": name, "error": str(exc)})
    return {"expected": len(seen), "verified": sum(counts.values()), "verification_counts": counts,
            "errors": errors, "pass": not errors}

PACKAGE = Path(__file__).resolve().parent


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def relative_path(name):
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or not p.parts:
        raise ValueError("Unsafe relative path: " + name)
    return p


def within(root, name):
    root = Path(root).resolve()
    p = (root / relative_path(name)).resolve()
    if not p.is_relative_to(root):
        raise ValueError("Path escapes its root: " + name)
    return p


def verify_one(path, expected, strict_bytes=False):
    if not path.is_file():
        return None
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        return None
    exact_bytes = size_bytes == expected["bytes"]
    if expected.get("size"):
        if strict_bytes and not exact_bytes:
            return None
        from PIL import Image
        try:
            with Image.open(path) as image:
                if list(image.size) != expected["size"]:
                    return None
                image.verify()
        except Exception:
            return None
        return "size_dimensions_decode" if exact_bytes else "dimensions_decode_relaxed"
    if not exact_bytes:
        return None
    return "file_size"


class Sources:
    def __init__(self, entries, roots):
        self.entries = {}
        for e in entries:
            if e["id"] in self.entries:
                raise ValueError("Duplicate source ID")
            for loc in e["locators"]:
                relative_path(loc)
            self.entries[e["id"]] = e
        self.roots = {k: Path(v).expanduser().resolve() for k, v in roots.items()}
        self.checked = {}
        self.lock = threading.Lock()

    def __call__(self, source_id):
        # Check each shared source once, including concurrent recipes.
        with self.lock:
            if source_id in self.checked:
                return self.checked[source_id]
            e = self.entries[source_id]
            root = self.roots.get(e["dataset"])
            if root is None:
                raise ValueError("Missing source root: " + e["dataset"])
            candidates = list(dict.fromkeys(within(root, loc) for loc in e["locators"]))
            for p in candidates:
                if p.is_file() and (not e.get("bytes") or p.stat().st_size == e["bytes"]):
                    self.checked[source_id] = p
                    return p
            raise FileNotFoundError("Missing or wrong source bytes: " + source_id + " (" + e["locators"][0] + ")")


def validate_metadata(public, recipes, sources, index):
    media = {m for r in public for m in r["media"]}
    paths = [r["package_path"] for r in recipes]
    if len(paths) != len(set(paths)) or set(paths) != media:
        raise ValueError("Recipes must cover every public media reference exactly once")
    if {e["package_path"] for e in index} != media:
        raise ValueError("Media index does not match recipes")
    source_ids = [s["id"] for s in sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Duplicate source IDs")
    valid = set(source_ids)
    for r in recipes:
        relative_path(r["package_path"])
        if not set(r["source_ids"]) <= valid:
            raise ValueError("Unknown recipe source")
    if len(public) != 5000 or len({r["id"] for r in public}) != 5000:
        raise ValueError("Expected the frozen 5,000-item benchmark")


def prepare_one(recipe, source, output_root, expected, ffmpeg, link=False, strict_bytes=False):
    target = within(output_root, recipe["package_path"])
    result = verify_one(target, expected, strict_bytes=strict_bytes)
    if result:
        return {"path": recipe["package_path"], "status": "resumed", "verification": result}
    if target.exists():
        raise ValueError("Existing output has wrong contents; move it aside: " + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".%d.%d.pending" % (os.getpid(), threading.get_ident()))
    try:
        if recipe["renderer"] == "copy":
            src = source(recipe["source_ids"][0])
            if link:
                try:
                    os.link(src, temp)
                except OSError:
                    shutil.copyfile(src, temp)
            else:
                shutil.copyfile(src, temp)
        else:
            render(recipe, source, temp, ffmpeg)
        result = verify_one(temp, expected, strict_bytes=strict_bytes)
        if not result:
            raise ValueError("Rebuilt media differs from frozen input: " + recipe["package_path"])
        # Recipes are unique and this run is the sole writer for each output.
        temp.replace(target)
        return {"path": recipe["package_path"], "status": "prepared", "verification": result}
    finally:
        if temp.exists():
            temp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-roots", type=Path, help="Dataset name to local directory JSON")
    p.add_argument("--output-root", type=Path, required=True, help="Separate prepared-data directory")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--ffmpeg", help="Override bundled imageio-ffmpeg executable")
    p.add_argument("--check-only", action="store_true", help="Check all required original source files without rendering")
    p.add_argument("--verify", action="store_true", help="Verify an existing prepared media directory")
    p.add_argument("--link", action="store_true", help="Use hard links for unchanged source videos when possible")
    p.add_argument(
        "--strict-bytes",
        action="store_true",
        help="Require exact compressed byte size match for rendered images (requires Pillow==10.4.0)",
    )
    p.add_argument("--limit", type=int, help="Prepare the first N recipes for a small local check")
    args = p.parse_args()
    output = args.output_root.expanduser().resolve()
    if output == PACKAGE or PACKAGE in output.parents:
        p.error("Use an output directory outside the public package")
    if args.jobs < 1:
        p.error("--jobs must be positive")
    public = read_jsonl(PACKAGE / "data/questions.jsonl")
    metadata = json.loads((PACKAGE / "data/media.json").read_text())
    recipes, entries = metadata["media"], metadata["sources"]
    index = [{"package_path": r["package_path"], **r["expected"]} for r in recipes]
    validate_metadata(public, recipes, entries, index)
    if args.verify:
        report = verify(output, index, strict_bytes=args.strict_bytes)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["pass"] else 1)
    if args.source_roots is None:
        p.error("--source-roots is required for preparation")
    source = Sources(entries, json.loads(args.source_roots.read_text()))
    if args.check_only:
        for entry in entries:
            source(entry["id"])
        print(json.dumps({"required_sources": len(entries), "verified": len(source.checked)}))
        return
    import imageio_ffmpeg
    ffmpeg = args.ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    expected = {e["package_path"]: e for e in index}
    output.mkdir(parents=True, exist_ok=True)
    if args.limit is not None:
        if args.limit < 1:
            p.error("--limit must be positive")
        recipes = recipes[:args.limit]
    report = {"expected_media": len(index), "selected_media": len(recipes), "outcomes": [], "errors": []}

    def run(r):
        try:
            return prepare_one(
                r,
                source,
                output,
                expected[r["package_path"]],
                ffmpeg,
                args.link,
                strict_bytes=args.strict_bytes,
            )
        except Exception as e:
            return {"path": r["package_path"], "status": "error", "error": str(e)}

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        for result in ex.map(run, recipes):
            report["errors" if result["status"] == "error" else "outcomes"].append(result)
            done = len(report["errors"]) + len(report["outcomes"])
            if done % 25 == 0:
                print(json.dumps({"processed": done, "total": len(recipes), "errors": len(report["errors"])}), flush=True)
    report["pass"] = not report["errors"]
    report["full_media_set"] = report["pass"] and len(recipes) == len(index)
    report["verification_counts"] = dict(collections.Counter(r["verification"] for r in report["outcomes"]))
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("outcomes", "errors")}))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
