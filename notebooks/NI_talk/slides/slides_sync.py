#!/usr/bin/env python3
"""Mirror the NI-talk Google Slides deck as one folder per slide, named by slide title.

Folders are keyed by the slide's stable objectId (recorded in manifest.json and in a
`.slide.json` marker inside each folder), so when a slide's title changes its folder is
renamed, and when a slide leaves the deck its folder moves to `_orphaned/`.

The Google APIs are reached through Claude's connectors, not from this script: Claude
saves a masked `read_presentation` result to a file and runs `sync` on it, and runs the
Drive calls that `ref` / `record` describe. See README.md.

Commands
  sync READ_JSON            reconcile folders with a saved deck read
  status                    list slides, folders, figure counts, Drive state
  ref FILE                  sha256 file reference + Drive target for uploading FILE
  record DIR --folder ID    store the Drive cache subfolder id for a slide folder
  record DIR --file NAME ID store the Drive file id of an uploaded figure
  set-cache ID              store the Drive cache root folder id in deck.json
"""
import argparse
import hashlib
import json
import mimetypes
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECK = ROOT / "deck.json"
MANIFEST = ROOT / "manifest.json"
ORPHANED = ROOT / "_orphaned"
MARKER = ".slide.json"
EMU_PER_IN = 914400
TITLE_MAX_TOP_IN = 0.7   # template titles sit at y≈0.25 in
SLUG_MAX = 60


def load_json(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def save_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def shape_text(el):
    tes = el.get("shape", {}).get("text", {}).get("textElements", [])
    return "".join(t.get("textRun", {}).get("content", "") for t in tes)


def max_font(el):
    sizes = [t["textRun"].get("style", {}).get("fontSize", {}).get("magnitude")
             for t in el.get("shape", {}).get("text", {}).get("textElements", [])
             if "textRun" in t]
    sizes = [s for s in sizes if s]
    return max(sizes) if sizes else 0


def slide_title(slide):
    """Largest-font text box near the top; falls back to largest font anywhere (title slide)."""
    cands = []
    for el in slide.get("pageElements", []):
        sh = el.get("shape")
        if not sh or sh.get("placeholder"):      # skip slide-number / citation placeholders
            continue
        txt = " ".join(shape_text(el).split())
        if not txt:
            continue
        top = el.get("transform", {}).get("translateY", 0) / EMU_PER_IN
        cands.append((0 <= top < TITLE_MAX_TOP_IN, max_font(el), -top, txt))
    if not cands:
        return f"untitled {slide['objectId']}"
    return max(cands)[3]


def slugify(title):
    s = title.lower().replace("’", "").replace("‘", "").replace("'", "")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    if len(s) > SLUG_MAX:
        s = s[:SLUG_MAX].rsplit("_", 1)[0]
    return s or "untitled"


def base_of(slug):
    return re.sub(r"__\d+$", "", slug)


def unique(path):
    n, p = 2, path
    while p.exists():
        p, n = path.with_name(f"{path.name}__{n}"), n + 1
    return p


def cmd_sync(args):
    deck = load_json(DECK, {})
    raw = json.loads(Path(args.read_json).read_text())
    pres = raw.get("content", raw)
    slides = pres["slides"]
    ids = [s["objectId"] for s in slides]
    start = ids.index(deck["first_slide_id"]) if deck.get("first_slide_id") in ids else 0
    slides = slides[start:]

    man = load_json(MANIFEST, {"slides": {}})
    old = man["slides"]
    seen, taken, new = set(), set(), {}
    infos = [(i, s["objectId"], slide_title(s)) for i, s in enumerate(slides)]

    # pass 1: existing slides keep their slug if the title's base slug is unchanged
    for i, sid, title in infos:
        prev = old.get(sid)
        if prev and base_of(prev["slug"]) == slugify(title) and prev["slug"] not in taken:
            new[sid] = {**prev, "title": title, "index": start + i}
            taken.add(prev["slug"])
    # pass 2: new or retitled slides get the base slug, suffixed if taken
    for i, sid, title in infos:
        if sid in new:
            continue
        base, n, slug = slugify(title), 2, slugify(title)
        while slug in taken:
            slug, n = f"{base}__{n}", n + 1
        taken.add(slug)
        new[sid] = {**old.get(sid, {}), "title": title, "slug": slug, "index": start + i}

    log, drive_todo = [], []
    # move every changed folder to a temp name first, so swaps can't collide
    moves = []
    for sid, e in new.items():
        prev = old.get(sid)
        dst = ROOT / e["slug"]
        src = ROOT / prev["slug"] if prev else None
        if src and src != dst and src.exists():
            tmp = src.with_name(f".tmp_{sid}")
            if not args.dry_run:
                src.rename(tmp)
            moves.append((tmp, dst, prev["slug"]))
        if prev and prev["slug"] != e["slug"] and e.get("drive_folder_id"):
            drive_todo.append({"action": "rename", "folder_id": e["drive_folder_id"], "title": e["slug"]})
    for tmp, dst, was in moves:
        if not args.dry_run:
            tmp.rename(dst)
        log.append(f"renamed  {was} -> {dst.name}")
    for sid, e in new.items():
        d = ROOT / e["slug"]
        if not d.exists():
            log.append(f"created  {e['slug']}")
            if not args.dry_run:
                d.mkdir()
        if not args.dry_run:
            save_json(d / MARKER, {"slide_id": sid, "title": e["title"]})
    for sid, prev in old.items():
        if sid in new:
            continue
        d = ROOT / prev["slug"]
        if d.exists():
            dst = unique(ORPHANED / prev["slug"])
            log.append(f"orphaned {prev['slug']} (slide removed from deck)")
            if not args.dry_run:
                ORPHANED.mkdir(exist_ok=True)
                d.rename(dst)
        if prev.get("drive_folder_id"):
            drive_todo.append({"action": "orphan", "folder_id": prev["drive_folder_id"], "title": prev["slug"]})

    if not args.dry_run:
        man = {"presentation_id": deck.get("presentation_id"),
               "revision_id": pres.get("revisionId"),
               "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "slides": dict(sorted(new.items(), key=lambda kv: kv[1]["index"]))}
        save_json(MANIFEST, man)
    print("\n".join(log) if log else "folders already match the deck")
    if drive_todo:
        print("\nDRIVE_TODO " + json.dumps(drive_todo))


def figures(d):
    return sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith("."))


def cmd_status(args):
    man = load_json(MANIFEST, {"slides": {}})
    deck = load_json(DECK, {})
    print(f"rev {man.get('revision_id')}  synced {man.get('synced_at')}  "
          f"drive cache {deck.get('drive_cache_folder_id')}")
    for sid, e in man["slides"].items():
        d = ROOT / e["slug"]
        n = len(figures(d)) if d.exists() else "MISSING"
        up = len(e.get("drive_files", {}))
        drive = "drive:" + ("yes" if e.get("drive_folder_id") else "-")
        print(f"{e['index'] + 1:3d}  {e['slug']:<62} figs={n}  {drive} up={up}")


def entry_for_dir(man, d):
    marker = Path(d) / MARKER
    if not marker.exists():
        sys.exit(f"{d} has no {MARKER}; run sync first or pass a slide folder")
    sid = json.loads(marker.read_text())["slide_id"]
    return sid, man["slides"][sid]


def cmd_ref(args):
    f = Path(args.file).resolve()
    man, deck = load_json(MANIFEST, {"slides": {}}), load_json(DECK, {})
    sid, e = entry_for_dir(man, f.parent)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    mime = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    print(json.dumps({
        "slide_id": sid, "slug": e["slug"], "file": f.name, "mime": mime,
        "bytes": f.stat().st_size,
        "base64Content": f"sha256:{sha}:{f}",
        "drive_parent": e.get("drive_folder_id"),
        "needs_folder": None if e.get("drive_folder_id") else
            {"title": e["slug"], "parentId": deck.get("drive_cache_folder_id")},
        "already_uploaded": e.get("drive_files", {}).get(f.name),
    }, indent=2))


def cmd_record(args):
    man = load_json(MANIFEST, {"slides": {}})
    sid, e = entry_for_dir(man, args.dir)
    if args.folder:
        e["drive_folder_id"] = args.folder
    if args.file:
        name, fid = args.file
        e.setdefault("drive_files", {})[name] = fid
    save_json(MANIFEST, man)
    print(f"recorded for {e['slug']}")


def cmd_set_cache(args):
    deck = load_json(DECK, {})
    deck["drive_cache_folder_id"] = args.folder_id
    save_json(DECK, deck)
    print("drive_cache_folder_id =", args.folder_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sync"); p.add_argument("read_json"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_sync)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    p = sub.add_parser("ref"); p.add_argument("file"); p.set_defaults(fn=cmd_ref)
    p = sub.add_parser("record"); p.add_argument("dir"); p.add_argument("--folder")
    p.add_argument("--file", nargs=2, metavar=("NAME", "ID")); p.set_defaults(fn=cmd_record)
    p = sub.add_parser("set-cache"); p.add_argument("folder_id"); p.set_defaults(fn=cmd_set_cache)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
