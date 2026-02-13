from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal, Optional

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


DTYPE_STR = Literal["float16", "bfloat16", "float32"]


def _str_to_torch_dtype(dtype: Optional[DTYPE_STR]) -> Optional[torch.dtype]:
    if dtype is None:
        return None
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


def merge_lora_to_base(
    base_model_path: str,
    lora_adapter_path: str,
    output_dir: str,
    *,
    dtype: Optional[DTYPE_STR] = None,
    device: Literal["cpu", "auto"] = "cpu",
) -> None:
    """
    Merge a LoRA/QLoRA adapter into a base HF model and save merged weights.

    - Loads base model and tokenizer from local directories (no network calls).
    - Attaches LoRA adapter with PEFT, merges, unloads adapter, and saves safetensors.
    - Writes tokenizer files alongside model to `output_dir`.

    Args:
        base_model_path: Local path to base HF model (e.g., Llama 3). Must contain config/tokenizer.
        lora_adapter_path: Local path to PEFT adapter (LoRA) weights directory.
        output_dir: Destination directory for merged model files.
        dtype: Optional compute dtype for loading ("float16", "bfloat16", or "float32").
        device: "cpu" to keep on CPU, or "auto" to let Accelerate shard across devices.
    """
    t0 = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    torch_dtype = _str_to_torch_dtype(dtype)

    # Prefer explicit CPU to avoid accidental GPU OOM in generic environments
    if device == "cpu":
        device_map = None
    elif device == "auto":
        device_map = "auto"
    else:
        raise ValueError("device must be 'cpu' or 'auto'")

    # Load config/tokenizer strictly from local paths
    _ = AutoConfig.from_pretrained(
        base_model_path,
        trust_remote_code=False,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        use_fast=True,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map=device_map,
        local_files_only=True,
    )

    model = PeftModel.from_pretrained(
        model,
        lora_adapter_path,
        is_trainable=False,
        local_files_only=True,
    )

    # Merge LoRA into base weights and drop adapter modules
    merged_model = model.merge_and_unload()

    # Persist merged weights and tokenizer (safetensors)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    elapsed = time.time() - t0
    print(
        f"[merge] Saved merged model to {out_path.resolve()} in {elapsed:.1f}s.\n"
        f"[merge] Files should include config.json, tokenizer.json, and model-*.safetensors."
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into a base HF model (local-only).",
    )
    parser.add_argument(
        "--base",
        dest="base_model_path",
        default=os.environ.get("BASE_MODEL_PATH"),
        help="Path to base model directory (env: BASE_MODEL_PATH)",
    )
    parser.add_argument(
        "--adapter",
        dest="lora_adapter_path",
        default=os.environ.get("LORA_ADAPTER_PATH"),
        help="Path to LoRA adapter directory (env: LORA_ADAPTER_PATH)",
    )
    parser.add_argument(
        "--out",
        dest="output_dir",
        default=os.environ.get("MERGED_MODEL_OUT", "merged-model"),
        help="Output directory for merged model (env: MERGED_MODEL_OUT)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default=os.environ.get("MERGE_DTYPE"),
        help="Optional load dtype; defaults to framework choice",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "auto"],
        default=os.environ.get("MERGE_DEVICE", "cpu"),
        help="'cpu' to stay on CPU; 'auto' lets Accelerate shard",
    )

    args = parser.parse_args()

    if not args.base_model_path or not Path(args.base_model_path).exists():
        raise SystemExit("--base (or BASE_MODEL_PATH) is required and must exist")
    if not args.lora_adapter_path or not Path(args.lora_adapter_path).exists():
        raise SystemExit("--adapter (or LORA_ADAPTER_PATH) is required and must exist")

    merge_lora_to_base(
        base_model_path=args.base_model_path,
        lora_adapter_path=args.lora_adapter_path,
        output_dir=args.output_dir,
        dtype=args.dtype,
        device=args.device,
    )


if __name__ == "__main__":
    main()

