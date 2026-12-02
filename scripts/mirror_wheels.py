"""Copy llama-cpp-python wheels from one HF dataset into another, keeping
the `{os}/{arch}/{build}/{version}/` layout `turbocpp pick-wheel` expects.

Point turbocpp at the copy with TURBOCPP_WHEEL_REPO=<dst>.

Usage (HF_TOKEN needs write scope on the destination dataset):

    # default: every CPU wheel `pick-wheel` can return for the pinned
    # llama-cpp-python version, on every platform (~250 MB), into
    # AIencoder/TurboCpp_Wheels
    HF_TOKEN=hf_… python scripts/mirror_wheels.py

    # or pick files yourself; globs match the full path or the file name
    HF_TOKEN=hf_… python scripts/mirror_wheels.py --dst you/llama-wheels \\
        --filter 'linux/x86_64/cuda12.4/0.3.36/*' \\
        --filter 'llama_cpp_python-0.3.36+basic_avx2_fma_f16c-*'

Wheels are downloaded to a temp dir, then uploaded in one commit. The Hub
deduplicates content, so re-running only uploads what changed.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import posixpath
import sys
import tempfile
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def default_paths(version: str) -> list[str]:
    """Repo paths of every CPU wheel pick-wheel can hand out for `version`."""
    from turboquant.cpu_features import PLATFORMS, candidate_urls

    paths: list[str] = []
    for plat in PLATFORMS:
        # Start from the top of the ladder so every tier is included.
        top = "basic_avx512_fma_f16c_vnni_vbmi_bf16_amx" if plat == "linux-x86_64" else None
        for url in candidate_urls(variant=top, version=version, plat=plat):
            paths.append(urllib.parse.unquote(url.split("/resolve/main/", 1)[1]))
    return paths


def main(argv=None) -> int:
    from turboquant.cpu_features import DEFAULT_WHEEL_REPO, LLAMA_CPP_VERSION

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", default=DEFAULT_WHEEL_REPO, help="source dataset id")
    p.add_argument("--dst", default="AIencoder/TurboCpp_Wheels", help="destination dataset id")
    p.add_argument(
        "--filter",
        action="append",
        default=[],
        help="glob over the full repo path or the file name (repeatable). "
        "default: pick-wheel's CPU wheels for --version",
    )
    p.add_argument(
        "--version",
        default=LLAMA_CPP_VERSION,
        help=f"llama-cpp-python version for the default selection (default: {LLAMA_CPP_VERSION})",
    )
    p.add_argument("--dry-run", action="store_true", help="list what would be copied")
    args = p.parse_args(argv)

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        sys.exit("pip install huggingface_hub")

    tok = os.environ.get("HF_TOKEN")
    if not tok and not args.dry_run:
        sys.exit("HF_TOKEN env var required (write scope on destination dataset)")

    api = HfApi(token=tok)
    print(f"listing {args.src} ...")
    src_files = set(api.list_repo_files(args.src, repo_type="dataset"))
    if args.filter:
        matched = sorted(
            f
            for f in src_files
            if any(
                fnmatch.fnmatch(f, pat) or fnmatch.fnmatch(posixpath.basename(f), pat)
                for pat in args.filter
            )
        )
    else:
        wanted = default_paths(args.version)
        missing = [f for f in wanted if f not in src_files]
        for f in missing:
            print(f"  warning: not in {args.src}: {f}", file=sys.stderr)
        matched = [f for f in wanted if f in src_files]

    print(f"matched {len(matched)} files; mirroring to {args.dst}")
    if args.dry_run:
        for f in matched[:50]:
            print("  ", f)
        if len(matched) > 50:
            print(f"  ... +{len(matched) - 50} more")
        return 0
    if not matched:
        return 1

    with tempfile.TemporaryDirectory() as td:
        # Exact paths as patterns: fetch precisely the matched files.
        local = snapshot_download(
            repo_id=args.src,
            repo_type="dataset",
            allow_patterns=matched,
            local_dir=td,
            token=tok,
        )
        print(f"downloaded into {local}, uploading ...")
        api.upload_folder(
            repo_id=args.dst,
            repo_type="dataset",
            folder_path=local,
            allow_patterns=matched,
            commit_message=f"mirror {len(matched)} wheels from {args.src}",
        )
    print(f"done. use them with: TURBOCPP_WHEEL_REPO={args.dst} turbocpp pick-wheel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
