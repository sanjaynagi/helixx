"""Idempotent downloader and SHA-256 verifier for helixx scientific validation datasets.

Raw data is always stored in `bench-data/validation/` (gitignored). Verified hashes are
written to `bench-data/validation/verified_manifest.json` so repeated runs skip downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from common import CACHE_DIR, REPO_ROOT

MANIFEST = REPO_ROOT / "scripts" / "validation" / "datasets.json"
VERIFIED = CACHE_DIR / "verified_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", action="append", help="Dataset ID (e.g. D1_1000g_phase3). Default: list status.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files.")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    verified = json.loads(VERIFIED.read_text()) if VERIFIED.exists() else {}

    if not args.dataset:
        print(f"Manifest baseline: {manifest['baseline_tag']} ({manifest['baseline_commit']})")
        for did, meta in manifest["datasets"].items():
            n_files = len(meta.get("files", []))
            status = meta.get("status", "listed")
            print(f"  {did:<20} files={n_files} status={status} — {meta['name']}")
        return 0

    for did in args.dataset:
        if did not in manifest["datasets"]:
            print(f"Unknown dataset: {did}", file=sys.stderr)
            return 2
        meta = manifest["datasets"][did]
        if meta.get("generated"):
            print(f"{did}: generated deterministically by scripts/validation/run_stdpopsim.py (no download needed).")
            continue
        files = meta.get("files", [])
        if not files:
            print(f"{did}: fetched dynamically via cloud API / R package during suite execution.")
            continue
        for entry in files:
            dest = CACHE_DIR / did / entry["name"]
            if not dest.exists():
                if args.verify_only:
                    print(f"MISSING: {dest}", file=sys.stderr)
                    return 1
                download(entry["url"], dest)
            digest = sha256_file(dest)
            expected = entry.get("sha256") or verified.get(str(dest.relative_to(CACHE_DIR)))
            if expected and digest != expected:
                print(f"SHA-256 MISMATCH for {dest}: got {digest}, expected {expected}", file=sys.stderr)
                return 1
            verified[str(dest.relative_to(CACHE_DIR))] = digest
            print(f"OK: {dest.name} ({dest.stat().st_size:,} bytes, sha256={digest[:12]}...)")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    VERIFIED.write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
