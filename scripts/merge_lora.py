#!/usr/bin/env python
from __future__ import annotations

"""
CLI wrapper to merge a LoRA/QLoRA adapter into a base HF model.

Usage examples:
  BASE_MODEL_PATH=/path/to/base \
  LORA_ADAPTER_PATH=/path/to/adapter \
  MERGED_MODEL_OUT=/path/to/out \
  python scripts/merge_lora.py --dtype float16 --device cpu

Or with explicit flags:
  python scripts/merge_lora.py \
    --base /path/to/base \
    --adapter /path/to/adapter \
    --out /path/to/out \
    --dtype float16 --device auto

Notes:
  - This script uses local_files_only=True; it will not download checkpoints.
  - Output directory will contain config.json, tokenizer files, and model-*.safetensors.
"""

from llm_ft.merge import main


if __name__ == "__main__":
    main()

