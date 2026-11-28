#!/usr/bin/env python3
"""Zero-proxy subset downloader for Meta Dynamic Replica given links.json."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import List, Tuple
from urllib.parse import urlparse


def _parse_links(links_json: Path, split: str) -> List[Tuple[str, str]]:
    """Parse Meta dynamic_stereo links.json entries for the requested split."""
    with links_json.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    split_obj = data.get(split, data.get("valid" if split == "val" else split))
    if split_obj is None:
        raise KeyError(f"Split '{split}' not found in {links_json}. Available keys: {list(data.keys())}")

    pairs: List[Tuple[str, str]] = []
    if isinstance(split_obj, dict):
        for fname, url in sorted(split_obj.items()):
            if isinstance(url, str):
                pairs.append((fname, url))
            elif isinstance(url, dict) and "download_url" in url:
                pairs.append((fname, url["download_url"]))
    elif isinstance(split_obj, list):
        for item in split_obj:
            if isinstance(item, str):
                fname = Path(urlparse(item).path).name or f"item_{len(pairs)}.zip"
                pairs.append((fname, item))
            elif isinstance(item, dict):
                url = item.get("download_url") or item.get("url")
                if url:
                    fname = item.get("filename") or Path(urlparse(url).path).name
                    pairs.append((fname, url))
    return pairs


def _zero_proxy_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    return env


def _download_with_resume(url: str, dest: Path, max_attempts: int = 200) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = _zero_proxy_env()
    for attempt in range(1, max_attempts + 1):
        cmd = [
            "curl",
            "--noproxy",
            "*",
            "--http1.1",
            "-fL",
            "-C",
            "-",
            "--retry",
            "0",
            "--connect-timeout",
            "25",
            "--speed-limit",
            "2048",
            "--speed-time",
            "60",
            "-o",
            str(dest),
            url,
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0:
            return
        print(
            f"[WARN] {dest.name} interrupted (rc={res.returncode}, attempt={attempt}/{max_attempts}); resuming in 3s...",
            flush=True,
        )
        time.sleep(3)
    raise RuntimeError(f"Failed downloading {url} -> {dest} after {max_attempts} attempts")


def _extract_archive(arc: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = arc.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(out_dir)
    elif name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(out_dir)
    else:
        raise ValueError(f"Unsupported archive format: {arc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a bounded subset of Dynamic Replica strictly zero-proxy")
    parser.add_argument("--links-json", required=True, help="Path to Meta dynamic_stereo links.json")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-seqs", type=int, default=40)
    parser.add_argument("--dest", default="/mnt/data/asymstream_pi4_data/dynamic_replica")
    parser.add_argument("--symlink", default="/home/zbf/Desktop/codecode/data/dynamic_replica")
    args = parser.parse_args()

    links_path = Path(args.links_json)
    if not links_path.is_file():
        print(f"[ERROR] links.json not found: {links_path}", file=sys.stderr)
        sys.exit(1)

    pairs = _parse_links(links_path, args.split)[: args.max_seqs]
    dest_root = Path(args.dest)
    split_dir = dest_root / args.split
    arc_dir = dest_root / "_archives" / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    arc_dir.mkdir(parents=True, exist_ok=True)

    symlink_path = Path(args.symlink)
    if not symlink_path.exists():
        symlink_path.parent.mkdir(parents=True, exist_ok=True)
        symlink_path.symlink_to(dest_root)

    for idx, (fname, url) in enumerate(pairs, start=1):
        arc = arc_dir / fname
        print(f"[{idx}/{len(pairs)}] Downloading {fname} (zero-proxy)...", flush=True)
        _download_with_resume(url, arc)
        print(f"[{idx}/{len(pairs)}] Extracting {fname} -> {split_dir}", flush=True)
        _extract_archive(arc, split_dir)
        arc.unlink(missing_ok=True)

    print(f"[DONE] Downloaded & extracted {len(pairs)} Dynamic Replica {args.split} archives into {split_dir}", flush=True)


if __name__ == "__main__":
    main()
