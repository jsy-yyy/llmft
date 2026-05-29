#!/usr/bin/env python
"""
Convert a merged Hugging Face model directory to GGUF for llama.cpp, and optionally
quantize to Q4_K_M if the llama.cpp quantize binary is available.

This is a thin wrapper around llama.cpp's `convert_hf_to_gguf.py` and `quantize`.
It does not download anything; all paths must be local.

Env vars (can be overridden by flags):
  - MERGED_MODEL_OUT: input HF model dir to convert (Step 3 output)
  - GGUF_OUT: output directory for GGUF files (default: ./gguf-out)
  - LLAMACPP_DIR: path to local llama.cpp repo containing the converter scripts
  - GGUF_QUANT: quantization type (default: Q4_K_M). Set to "none" to skip quant.

Examples:
  MERGED_MODEL_OUT=/path/to/merged \
  GGUF_OUT=/path/to/gguf \
  LLAMACPP_DIR=~/src/llama.cpp \
  python scripts/convert_to_gguf.py --model-name my-llama3-sft

If quantization is skipped, you'll get an f16 GGUF file.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_converter(llama_dir: Path) -> Path:
    candidates = [
        llama_dir / "convert_hf_to_gguf.py",
        llama_dir / "scripts" / "convert_hf_to_gguf.py",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        (
            "convert_hf_to_gguf.py not found under "
            f"{llama_dir}. Clone llama.cpp and set LLAMACPP_DIR."
        )
    )


def find_quantize(llama_dir: Path) -> Path | None:
    candidates = [
        llama_dir / "build" / "bin" / "quantize",
        llama_dir / "quantize",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    return None


def run(cmd: list[str]) -> None:
    print("[gguf] $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HF -> GGUF converter wrapper")
    parser.add_argument(
        "--in",
        dest="in_dir",
        default=os.environ.get("MERGED_MODEL_OUT"),
        help="Merged HF model dir (env: MERGED_MODEL_OUT)",
    )
    parser.add_argument(
        "--out",
        dest="out_dir",
        default=os.environ.get("GGUF_OUT", "gguf-out"),
        help="GGUF output directory (env: GGUF_OUT)",
    )
    parser.add_argument(
        "--llama",
        dest="llama_dir",
        default=os.environ.get("LLAMACPP_DIR"),
        help="Path to llama.cpp repo (env: LLAMACPP_DIR)",
    )
    parser.add_argument(
        "--model-name",
        dest="model_name",
        default=os.environ.get("MODEL_NAME", "model"),
        help="Model name for output filename",
    )
    parser.add_argument(
        "--quant",
        dest="quant",
        default=os.environ.get("GGUF_QUANT", "Q4_K_M"),
        help='Quant type (e.g., Q4_K_M). Use "none" to skip.',
    )

    args = parser.parse_args()

    if not args.in_dir or not Path(args.in_dir).exists():
        sys.exit("--in (or MERGED_MODEL_OUT) is required and must exist")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.llama_dir:
        sys.exit("--llama (or LLAMACPP_DIR) is required to locate converter scripts")
    llama_dir = Path(args.llama_dir).expanduser().resolve()

    converter = find_converter(llama_dir)
    f16_path = out_dir / f"{args.model_name}-f16.gguf"

    # Run HF->GGUF conversion to f16 first
    # Note: converter flags evolve; try a common set, and fall back to minimal invocation on error.
    try:
        run([
            sys.executable,
            str(converter),
            "--outtype",
            "f16",
            "--outfile",
            str(f16_path),
            str(Path(args.in_dir)),
        ])
    except subprocess.CalledProcessError:
        # Fallback without --outfile if unsupported; converter will place file in CWD.
        run([sys.executable, str(converter), "--outtype", "f16", str(Path(args.in_dir))])
        # Try to locate produced f16 file
        produced = sorted(out_dir.glob("*.gguf")) + sorted(Path.cwd().glob("*-f16.gguf"))
        if produced:
            f16_path = produced[-1]
        else:
            sys.exit("Conversion succeeded but could not find f16 GGUF output.")

    print(f"[gguf] f16 GGUF at: {f16_path}")

    # Optionally quantize
    if args.quant.lower() == "none":
        print("[gguf] Skipping quantization as requested (GGUF_QUANT=none).")
        return

    quantize_bin = find_quantize(llama_dir)
    if not quantize_bin:
        print(
            "[gguf] quantize binary not found. Build llama.cpp to enable quantization.\n",
            f"[gguf] Kept f16 file at: {f16_path}",
        )
        return

    qtype = args.quant
    q_out = out_dir / f"{args.model_name}-{qtype}.gguf"
    # llama.cpp quantize usage: quantize input.gguf output.gguf TYPE
    run([str(quantize_bin), str(f16_path), str(q_out), qtype])
    if not q_out.exists():
        sys.exit("Quantization finished without producing expected output.")
    print(f"[gguf] Quantized GGUF at: {q_out}")


if __name__ == "__main__":
    main()
