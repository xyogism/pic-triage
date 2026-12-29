#!/usr/bin/env python3
import argparse, base64, io, json, os, re, sys, time, urllib.request
from pathlib import Path
from PIL import Image, ImageOps, ImageStat

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
PASS1_MODEL = "qwen3.5:9b"
PASS2_MODEL = "huihui_ai/Qwen3.8-abliterated:27b-q4_K_M"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SKIP_DIRS = {".Trash", ".Trashes", "@eaDir", ".thumbnails", "__MACOSX", ".git"}

P1_PROMPT = (
    "Quick photo triage. Reply ONLY with compact JSON on one line, no markdown:\n"
    '{"keep": true/false, "kind": "photo|screenshot|meme|blurry|accidental|document", '
    '"nsfw": true/false, "reason": "short 5-10 word reason"}\n'
    "Set keep=false ONLY for obvious junk: blurry/out-of-focus shots, pocket/ceiling/floor accidents, "
    "blank images, or throwaway screenshots. Set keep=true for any real photo, person, scene, meme, or anything worth closer review."
)

P2_PROMPT = (
    "You are curating a personal photo library for a business portal and social media. "
    "Reply ONLY with compact JSON on one line, no markdown:\n"
    '{"bucket": "Portal-Shortlist|Social-Media|Meme|NSFW|Keep|Potential-Delete", '
    '"portal_score": 0-10, "social_score": 0-10, "nsfw": true/false, "meme": true/false, '
    '"incidental": true/false, "tags": ["3-6 short lowercase tags"], '
    '"summary": "1 concise sentence describing the photo and why it fits that bucket"}\n'
    "Be discerning: Portal-Shortlist requires clean, intentional, high-taste visuals (portal_score >= 7). "
    "Set nsfw=true only for actual nudity/explicit content (not merely shirtless beach/casual shots)."
)

def scan_images(root: Path):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            p = Path(dirpath) / fn
            if p.suffix.lower() in EXTS:
                files.append(p)
    return files

def load_jsonl(path: Path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if "rel" in row:
                out[row["rel"]] = row
        except Exception:
            pass
    return out

def append_jsonl(path: Path, row: dict):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def prep_image(path: Path, max_side=768):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if max(w, h) < 256:
                return None, f"tiny thumbnail ({w}x{h})"
            gray = im.convert("L")
            if ImageStat.Stat(gray).stddev[0] < 4.0:
                return None, "blank or solid-color image"
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode("ascii"), None
    except Exception as e:
        return None, f"unreadable/corrupt: {e}"

def extract_json(text: str):
    clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    i, j = clean.find("{"), clean.rfind("}")
    if i == -1 or j == -1 or j <= i:
        raise ValueError(f"no JSON object in: {clean[:160]!r}")
    return json.loads(clean[i : j + 1])

def call_ollama(model: str, b64: str, prompt: str, timeout=120):
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"num_predict": 512, "num_ctx": 4096, "temperature": 0.2},
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = round(time.time() - t0, 1)
    msg = data.get("message", {})
    raw = msg.get("content") or msg.get("thinking") or ""
    return extract_json(raw), dt

def write_reports(out_dir: Path, p1: dict, p2: dict):
    portal, social, memes, nsfw, delete, errs = [], [], [], [], [], []
    for rel, r in p2.items():
        if r.get("error"):
            errs.append(r)
            continue
        b = r.get("bucket", "")
        if r.get("nsfw") or b == "NSFW":
            nsfw.append(r)
        else:
            if b == "Portal-Shortlist" or r.get("portal_score", 0) >= 7:
                portal.append(r)
            if b == "Social-Media" or r.get("social_score", 0) >= 7:
                social.append(r)
            if r.get("meme") or b == "Meme":
                memes.append(r)
            if b == "Potential-Delete":
                delete.append(r)
    for rel, r in p1.items():
        if rel in p2:
            continue
        if r.get("error"):
            errs.append(r)
        elif not r.get("keep"):
            delete.append(r)

    portal.sort(key=lambda x: (x.get("portal_score", 0), x.get("social_score", 0)), reverse=True)
    social.sort(key=lambda x: (x.get("social_score", 0), x.get("portal_score", 0)), reverse=True)

    def dump(name, title, rows, detailed=True):
        lines = [f"# {title} ({len(rows)})\n"]
        for r in rows:
            if detailed and "portal_score" in r:
                tags = ", ".join(r.get("tags", []))
                lines.append(
                    f"- `{r['rel']}` — **{r.get('bucket')}** "
                    f"(portal={r.get('portal_score')}, social={r.get('social_score')}, nsfw={r.get('nsfw')}) — "
                    f"{r.get('summary', '')} *({tags})*"
                )
            elif r.get("error"):
                lines.append(f"- `{r['rel']}` — **ERROR**: `{r['error']}`")
            else:
                lines.append(f"- `{r['rel']}` — {r.get('kind', 'junk')}: {r.get('reason', '')}")
        (out_dir / name).write_text("\n".join(lines) + "\n")

    dump("portal-shortlist.md", "Portal Shortlist", portal)
    dump("social-shortlist.md", "Social Media Shortlist", social)
    dump("memes.md", "Memes", memes)
    dump("nsfw-review.md", "NSFW Review (Encrypted Vault Candidates)", nsfw)
    dump("potential-delete.md", "Potential Delete (Dry Run)", delete, detailed=False)
    dump("errors.md", "Errors / Unreadable", errs, detailed=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="Directory of images to scan (read-only)")
    ap.add_argument("--out", default=str(Path.home() / "pic-triage-out"))
    ap.add_argument("--batch", type=int, default=100, help="Images per 2-pass batch")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for a test run")
    args = ap.parse_args()

    root = Path(args.source).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    p1_path, p2_path = out_dir / "pass1.jsonl", out_dir / "pass2.jsonl"

    files = scan_images(root)
    if args.limit > 0:
        files = files[: args.limit]
    p1, p2 = load_jsonl(p1_path), load_jsonl(p2_path)
    total = len(files)
    print(f"Found {total} images in {root} (already done: p1={len(p1)}, p2={len(p2)})", flush=True)

    for start in range(0, total, args.batch):
        chunk = files[start : start + args.batch]
        print(f"\n=== Batch {start+1}-{min(start+args.batch, total)} / {total} ===", flush=True)

        # Pass 1: fast pre-filter + rana:9b
        survivors = []
        p1_err = 0
        for path in chunk:
            rel = str(path.relative_to(root))
            if rel in p1:
                if p1[rel].get("keep") or p1[rel].get("nsfw"):
                    survivors.append((rel, path))
                continue
            b64, skip_reason = prep_image(path)
            if skip_reason:
                row = {"rel": rel, "pass": 1, "keep": False, "kind": "prefilter", "nsfw": False, "reason": skip_reason}
                p1[rel] = row
                append_jsonl(p1_path, row)
                print(f"[P1 skip] {rel} ({skip_reason})", flush=True)
                continue
            try:
                res, dt = call_ollama(PASS1_MODEL, b64, P1_PROMPT, timeout=90)
                row = {"rel": rel, "pass": 1, "dt": dt, **res}
                p1[rel] = row
                append_jsonl(p1_path, row)
                keep = bool(row.get("keep")) or bool(row.get("nsfw"))
                p1_err = 0
                print(f"[P1 {'KEEP' if keep else 'drop'} {dt}s] {rel} -> {row.get('kind')}: {row.get('reason')}", flush=True)
                if keep:
                    survivors.append((rel, path))
            except Exception as e:
                row = {"rel": rel, "pass": 1, "keep": True, "error": str(e)}
                p1[rel] = row
                append_jsonl(p1_path, row)
                survivors.append((rel, path))
                print(f"[P1 err -> P2] {rel}: {e}", flush=True)
                p1_err += 1
                if p1_err >= 5:
                    sys.exit("ABORT: 5 consecutive Pass 1 errors")

        # Pass 2: Qwen3.8-abliterated:27b on survivors only
        p2_err = 0
        for rel, path in survivors:
            if rel in p2:
                continue
            b64, skip_reason = prep_image(path, max_side=768)
            if skip_reason:
                continue
            try:
                res, dt = call_ollama(PASS2_MODEL, b64, P2_PROMPT, timeout=150)
                row = {"rel": rel, "pass": 2, "dt": dt, **res}
                p2[rel] = row
                append_jsonl(p2_path, row)
                p2_err = 0
                print(f"[P2 {dt}s] {rel} -> {row.get('bucket')} (portal={row.get('portal_score')}, social={row.get('social_score')})", flush=True)
            except Exception as e:
                row = {"rel": rel, "pass": 2, "error": str(e)}
                p2[rel] = row
                append_jsonl(p2_path, row)
                print(f"[P2 err] {rel}: {e}", flush=True)
                p2_err += 1
                if p2_err >= 5:
                    write_reports(out_dir, p1, p2)
                    sys.exit("ABORT: 5 consecutive Pass 2 errors")

        write_reports(out_dir, p1, p2)
        print(f"Updated reports in {out_dir}", flush=True)

    print("\nAll done (dry run — zero source files modified).", flush=True)

if __name__ == "__main__":
    main()
