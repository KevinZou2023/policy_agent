#!/usr/bin/env python
"""Download Qwen2.5-7B-Instruct to a local directory.

The script prefers Hugging Face and can fall back to ModelScope. It never writes
inside raw data directories; the default target is the local model cache path
used by the llm_admission config.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path


LOG = logging.getLogger("download_qwen25_local")


def _download_hf(model_id: str, output_dir: Path, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return output_dir


def _download_modelscope(model_id: str, output_dir: Path, revision: str | None) -> Path:
    from modelscope import snapshot_download

    snapshot_download(
        model_id=model_id,
        revision=revision,
        local_dir=str(output_dir),
    )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", default="/mnt/d/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--provider", choices=["auto", "huggingface", "modelscope"], default="auto")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--no-proxy", action="store_true", help="Unset HTTP(S)/ALL proxy env vars before downloading.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    if args.no_proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(key, None)
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    providers = [args.provider] if args.provider != "auto" else ["huggingface", "modelscope"]
    last_error: Exception | None = None
    for provider in providers:
        try:
            LOG.info("Downloading %s via %s into %s", args.model_id, provider, output_dir)
            if provider == "huggingface":
                path = _download_hf(args.model_id, output_dir, args.revision)
            else:
                path = _download_modelscope(args.model_id, output_dir, args.revision)
            LOG.info("Download complete: %s", path)
            return 0
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            LOG.warning("%s download failed: %s", provider, exc)

    raise RuntimeError(f"All download providers failed for {args.model_id}") from last_error


if __name__ == "__main__":
    raise SystemExit(main())
