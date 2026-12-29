#!/usr/bin/env python3
import argparse, base64, io, json, os, random, sys, time, urllib.request
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SKIP_DIRS = {".git", ".Trash", ".Trash-1000", ".thumbnails", ".cache", "node_modules", "@eaDir", "__pycache__"}
PROMPT = (
    "Analyze this image carefully and return ONLY valid JSON with these keys:\n"
    '- "bucket": one of "Portal-Shortlist", "Social-Media", "Funny-Meme", "Keepers", "Potential-Delete", "NSFW-Cryptomator"\n'
    '- "portal_score": integer 0-10 (fit for a movement/yoga/art/community business portal: "sacred space that is also down to party"; 0 if nsfw or accidental/screenshot)\n'
    '- "social_score": integer 0-10 (how well this would perform on social media)\n'
    '- "is_meme": boolean (true if funny meme or shareable joke image)\n'
    '- "is_nsfw": boolean (true for nudity or explicit adult content)\n'
    '- "is_incidental": boolean (true for random phone screenshots, blurry/pocket shots, temp receipts/notes)\n'
    '- "tags": array of 3 to 6 short lowercase tags\n'
    '- "verdict": one sharp sentence judging what it is and why it belongs in that bucket'
)

def api(path: str, payload: dict | None = None, timeout: int = 90) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:11434{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def list_vision_models() -> list[str]:
    models = []
    for m in api("/api/tags").get("models", []):
        name = m["name"]
        caps = api("/api/show", {"name": name}).get("capabilities", [])
        if "vision" in caps:
            models.append(name)
    return sorted(models)

def find_images(root: Path, limit: int, seed: int) -> tuple[int, list[Path]]:
    by_dir: dict[Path, list[Path]] = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _e: None):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        dp = Path(dirpath)
        imgs = [dp / f for f in sorted(filenames) if Path(f).suffix.lower() in EXTS]
        if imgs:
            by_dir[dp] = imgs
            total += len(imgs)
    if not by_dir:
        return 0, []
    rng = random.Random(seed)
    dirs = list(by_dir.keys())
    rng.shuffle(dirs)
    for d in dirs:
        rng.shuffle(by_dir[d])
    picks = []
    while len(picks) < limit and dirs:
        next_dirs = []
        for d in dirs:
            if by_dir[d] and len(picks) < limit:
                picks.append(by_dir[d].pop())
            if by_dir[d]:
                next_dirs.append(d)
        dirs = next_dirs
    return total, picks

def encode_image(path: Path) -> str:
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(path.read_bytes()).decode("ascii")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="Any general directory to scan (read-only, recursive)")
    ap.add_argument("--limit", type=int, default=5, help="Sample size across subfolders (default 5)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for repeatable sampling")
    ap.add_argument("--models", nargs="*", help="Optional explicit model list")
    args = ap.parse_args()

    root = Path(args.folder).expanduser().resolve()
    total, files = find_images(root, args.limit, args.seed)
    if not files:
        sys.exit(f"No supported images ({', '.join(sorted(EXTS))}) found under {root}")

    models = args.models if args.models else list_vision_models()
    print(f"Found {total} images under {root}; sampling {len(files)} across subfolders:")
    for p in files:
        print(f"  * {p.relative_to(root)}")
    print(f"Benchmarking {len(models)} vision models:")
    for m in models:
        print(f"  - {m}")

    encoded = {p: encode_image(p) for p in files}
    results = {m: [] for m in models}

    for m in models:
        print(f"\n=== {m} ===")
        for i, p in enumerate(files, 1):
            t0 = time.monotonic()
            try:
                resp = api("/api/chat", {
                    "model": m,
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 350, "num_ctx": 4096, "temperature": 0.2},
                    "messages": [{"role": "user", "content": PROMPT, "images": [encoded[p]]}],
                })
                dt = time.monotonic() - t0
                raw = resp["message"]["content"]; s, e = raw.find("{"), raw.rfind("}"); parsed = json.loads(raw[s:e+1])
                results[m].append((p.relative_to(root), dt, parsed, None))
                print(
                    f"[{i}/{len(files)}] {dt:5.1f}s | {parsed.get('bucket')} | "
                    f"portal={parsed.get('portal_score')} social={parsed.get('social_score')} "
                    f"nsfw={parsed.get('is_nsfw')} meme={parsed.get('is_meme')} | "
                    f"{p.relative_to(root)} -> {parsed.get('verdict')}"
                )
            except Exception as e:
                dt = time.monotonic() - t0
                results[m].append((p.relative_to(root), dt, {}, str(e)))
                print(f"[{i}/{len(files)}] {dt:5.1f}s | ERROR {p.relative_to(root)}: {e}", file=sys.stderr)

    out_path = Path.home() / "pic-triage-out" / "benchmark.md"
    lines = ["# Vision Model Benchmark\n"]
    for m in models:
        times = [dt for _, dt, _, err in results[m] if not err]
        avg = (sum(times) / len(times)) if times else 0.0
        lines.append(f"## `{m}` (avg {avg:.1f}s/img)\n")
        for rel, dt, d, err in results[m]:
            if err:
                lines.append(f"- `{rel}` ({dt:.1f}s): **ERROR** `{err}`")
            else:
                lines.append(
                    f"- `{rel}` ({dt:.1f}s) — **{d.get('bucket')}** "
                    f"(portal={d.get('portal_score')}, social={d.get('social_score')}, "
                    f"nsfw={d.get('is_nsfw')}, meme={d.get('is_meme')}, inc={d.get('is_incidental')}): "
                    f"{d.get('verdict')} *(tags: {', '.join(d.get('tags', []))})*"
                )
        lines.append("")
    out_path.write_text("\n".join(lines))
    print(f"\nSaved full comparison to: {out_path}")

if __name__ == "__main__":
    main()
