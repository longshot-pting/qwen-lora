"""Download the complete Qwen3.5-4B snapshot for local training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


REPO_ID = "Qwen/Qwen3.5-4B"
DEFAULT_ROOT = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check")


def verify_snapshot(model_dir: Path) -> tuple[int, int]:
    config = model_dir / "config.json"
    if not config.is_file():
        raise RuntimeError(f"Missing model config: {config}")
    json.loads(config.read_text(encoding="utf-8"))
    if not any((model_dir / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        raise RuntimeError(f"Missing tokenizer in {model_dir}")

    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        if not weight_map:
            raise RuntimeError(f"Empty weight index: {index}")
        weight_files = [model_dir / name for name in sorted(set(weight_map.values()))]
    else:
        weight_files = sorted(model_dir.glob("*.safetensors"))
    missing = [str(path) for path in weight_files if not path.is_file() or path.stat().st_size == 0]
    if not weight_files or missing:
        raise RuntimeError(f"Missing or empty weight files: {missing or model_dir}")
    return len(weight_files), sum(path.stat().st_size for path in weight_files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest-root", type=Path, default=DEFAULT_ROOT,
                        help="The model is stored in DEST_ROOT/Qwen3.5-4B")
    parser.add_argument("--revision", help="Hub revision; defaults to the selected hub's default")
    parser.add_argument("--hub", choices=("huggingface", "modelscope"), default="huggingface")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--endpoint", help="Optional mirror URL for the selected hub")
    parser.add_argument("--proxy", help="HTTP(S) proxy URL used by the download")
    parser.add_argument("--dry-run", action="store_true", help="Print paths without writing or connecting")
    parser.add_argument("--check-only", action="store_true", help="Check existing files without connecting")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.dry_run and args.check_only:
        parser.error("--dry-run and --check-only cannot be combined")

    dest_root = args.dest_root.expanduser().resolve()
    model_dir = dest_root / "Qwen3.5-4B"
    revision = args.revision or ("main" if args.hub == "huggingface" else None)
    print(f"Repository: {REPO_ID} ({revision or 'hub default'}) on {args.hub}", flush=True)
    print(f"Model directory: {model_dir}", flush=True)
    if args.dry_run:
        return

    if not args.check_only:
        if args.proxy:
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                os.environ[name] = args.proxy
        if args.hub == "huggingface":
            os.environ.setdefault("HF_HOME", str(dest_root / ".cache" / "huggingface"))
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=REPO_ID, revision=revision, local_dir=model_dir,
                              max_workers=args.workers, endpoint=args.endpoint)
        else:
            os.environ.setdefault("MODELSCOPE_CACHE", str(dest_root / ".cache" / "modelscope"))
            from modelscope import snapshot_download

            snapshot_download(model_id=REPO_ID, revision=revision, local_dir=str(model_dir),
                              max_workers=args.workers, endpoint=args.endpoint)

    try:
        shards, size = verify_snapshot(model_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Snapshot check failed: {exc}") from exc
    print(f"Ready: {shards} weight file(s), {size / 1024**3:.2f} GiB", flush=True)
    print(f"Train with: MODEL_ID={model_dir} bash scripts/train.sh", flush=True)


if __name__ == "__main__":
    main()
