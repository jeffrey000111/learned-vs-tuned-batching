"""Measure BERT encoder batch latency on a GPU (post-hoc check, Deviation 6).

Tests the *shape* of the processing-time model,
``time = fixed + per_token * batch_size * length``, on a data-centre GPU:
its linear extrapolation above batch size 8 and whether latency rises in
steps at larger batches. It does not measure the T4 parameters the
simulator uses, and nothing here replaces them.

Method: Hugging Face ``BertModel`` (encoder, no task head) in FP16,
inference mode, random token ids with a full attention mask.

* Main grid: batch sizes 1, 2, 4, ..., 64 at sequence lengths 128 and 384,
  for bert-base-uncased and bert-large-uncased. Every configuration is
  warmed up; then each round times every configuration once, in an order
  shuffled afresh every round; the median over rounds is reported.
* Fine sweep (for the step check): every batch size from 1 to 64, same
  lengths and models, fewer rounds, also shuffled.

Timing uses CUDA events around one forward pass, synchronised after it.

Weights. The cluster this was run on has no internet access, so the
checkpoints cannot be downloaded. The models are built from the published
configurations of the two checkpoints (``CONFIGS``) with randomly
initialised weights. The amount of computation and the kernels used depend
on the shapes, not on the weight values. ``--weights pretrained`` loads the
real checkpoints where they are available.

Writes one JSON file (``--out``). The record holds GPU model, driver, CUDA,
torch and transformers versions; no host name.

Usage (on a GPU node, never on a login node):
    python scripts/measure_gpu_latency.py --out results/real_latency_gpu/a100.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import BertConfig, BertModel

MAIN_BATCHES = (1, 2, 4, 8, 16, 32, 64)
FINE_BATCHES = tuple(range(1, 65))
LENGTHS = (128, 384)
WARMUP = 10
ROUNDS = 30
FINE_WARMUP = 3
FINE_ROUNDS = 10
SEED = 0
# Published config.json of the two Hugging Face checkpoints (architecture fields).
CONFIGS: dict[str, dict[str, Any]] = {
    "bert-base-uncased": {
        "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
        "intermediate_size": 3072,
    },
    "bert-large-uncased": {
        "hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16,
        "intermediate_size": 4096,
    },
}
COMMON = {"vocab_size": 30522, "max_position_embeddings": 512, "type_vocab_size": 2,
          "hidden_act": "gelu", "layer_norm_eps": 1e-12, "pad_token_id": 0}


def build(name: str, weights: str) -> BertModel:
    if weights == "pretrained":
        model = BertModel.from_pretrained(name, add_pooling_layer=False)
    else:
        model = BertModel(BertConfig(**COMMON, **CONFIGS[name]), add_pooling_layer=False)
    return model.half().cuda().eval()


def nvidia_smi(field: str) -> str:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    index = torch.cuda.current_device()
    return out[index].strip() if index < len(out) else out[0].strip()


def driver_cuda_version() -> str:
    text = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    marker = "CUDA Version:"
    return text.split(marker, 1)[1].split()[0] if marker in text else "unknown"


def time_once(model: BertModel, inputs: dict[str, torch.Tensor]) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    model(**inputs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3


def measure(
    models: dict[str, BertModel], batches: tuple[int, ...], warmup: int, rounds: int,
    seed: int, label: str,
) -> list[dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    keys = [(name, b, length) for name in models for b in batches for length in LENGTHS]
    inputs = {}
    for name, b, length in keys:
        ids = torch.randint(1000, 30000, (b, length), generator=generator).cuda()
        inputs[(name, b, length)] = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    samples: dict[tuple[str, int, int], list[float]] = {k: [] for k in keys}
    peak: dict[tuple[str, int, int], int] = {}
    order = list(keys)
    shuffler = random.Random(seed)
    with torch.inference_mode():
        for key in keys:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(warmup):
                models[key[0]](**inputs[key])
            torch.cuda.synchronize()
            peak[key] = int(torch.cuda.max_memory_allocated())
        for index in range(rounds):
            shuffler.shuffle(order)
            for key in order:
                samples[key].append(time_once(models[key[0]], inputs[key]))
            print(f"{label}: round {index + 1}/{rounds}", flush=True)
    return [
        {
            "model": name, "batch_size": b, "seq_len": length,
            "median_s": float(np.median(samples[(name, b, length)])),
            "p10_s": float(np.percentile(samples[(name, b, length)], 10)),
            "p90_s": float(np.percentile(samples[(name, b, length)], 90)),
            "peak_memory_bytes": peak[(name, b, length)],
            "samples_s": samples[(name, b, length)],
        }
        for name, b, length in keys
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", choices=["random", "pretrained"], default="random")
    parser.add_argument("--skip-fine", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device; run this on a GPU node")

    torch.manual_seed(SEED)
    started = time.time()
    models = {name: build(name, args.weights) for name in CONFIGS}
    main_grid = measure(models, MAIN_BATCHES, WARMUP, ROUNDS, SEED, "main")
    fine = [] if args.skip_fine else measure(
        models, FINE_BATCHES, FINE_WARMUP, FINE_ROUNDS, SEED + 1, "fine")
    any_model = next(iter(models.values()))
    record = {
        "exploratory": True,
        "purpose": "check the shape of the processing-time model on a data-centre GPU",
        "models": {name: {**COMMON, **cfg} for name, cfg in CONFIGS.items()},
        "weights": args.weights,
        "precision": "fp16",
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "gpu_memory_total": nvidia_smi("memory.total"),
            "driver": nvidia_smi("driver_version"),
            "driver_cuda_version": driver_cuda_version(),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "attention_implementation": any_model.config._attn_implementation,
        },
        "method": {
            "timer": "CUDA events around one forward pass, synchronised",
            "main": {"batch_sizes": list(MAIN_BATCHES), "warmup_per_config": WARMUP,
                     "rounds": ROUNDS},
            "fine": None if args.skip_fine else {
                "batch_sizes": [FINE_BATCHES[0], FINE_BATCHES[-1]],
                "warmup_per_config": FINE_WARMUP, "rounds": FINE_ROUNDS},
            "lengths": list(LENGTHS),
            "order": "shuffled every round", "statistic": "median", "seed": SEED,
        },
        "measurements": main_grid,
        "fine_sweep": fine,
        "wall_seconds": time.time() - started,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out} in {record['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
