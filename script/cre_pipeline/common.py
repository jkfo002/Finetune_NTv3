#!/usr/bin/env python3
"""Shared helpers for the CRE inference pipeline.

The scripts in this folder are intentionally independent from the existing
ad-hoc inference examples. They reuse the project model/dataset APIs, while
keeping all runtime choices configurable from CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import toml
import torch
from torch.amp.autocast_mode import autocast


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.dataset import GenomeBigWigDataset
from model.head import HFModelWithHead_Infer
from model.utils import (
    init_model,
    init_moe_model,
    load_Data,
    load_ckpt_with_compile,
    load_config,
    init_config,
    transform_fn,
)


DNA_ALPHABET = np.array(list("ACGT"))


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="config/fineturn_my.toml", help="Project TOML config.")
    parser.add_argument("--ckpt", required=True, help="Model checkpoint path.")
    parser.add_argument("--device", default=None, help="Torch device. Defaults to cuda if available.")
    parser.add_argument("--compile-model", action="store_true", help="Compile model when loading checkpoint.")
    parser.add_argument("--strict", action="store_true", help="Strict checkpoint loading.")


def add_sample_order_args(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument(
        "--sample-order",
        required=required,
        help=(
            "JSON/TOML file mapping group name -> list of track indices "
            "(e.g. config/sample_order.toml). Optional [delta] table defines "
            "explicit contrast pairs: name = [lhs_group, rhs_group]."
        ),
    )


def add_dataloader_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-regions", type=int, default=None, help="Limit regions for smoke tests.")


def load_project_config(config_path: str) -> Dict[str, Any]:
    config = load_config(config_path)
    config = init_config(config)
    return config


def resolve_device(device: Optional[str] = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model_for_inference(
    config: Mapping[str, Any],
    ckpt_path: str,
    device: Optional[str] = None,
    *,
    compile_model: bool = False,
    strict: bool = False,
    saliency: bool = False,
):
    config_dict = dict(config)
    if config_dict.get("use_moe", False):
        from model.moe import HFModelWithMoE_Infer  # noqa: WPS433

        model, tokenizer = init_moe_model(config_dict, HFModelWithMoE_Infer)
    else:
        model, tokenizer = init_model(config_dict, HFModelWithHead_Infer)
    device = resolve_device(device)
    model = load_ckpt_with_compile(
        model,
        ckpt_path,
        device,
        compile=compile_model,
        strict=strict,
    )
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(data: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w") as handle:
        json.dump(to_jsonable(data), handle, indent=2, sort_keys=True)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def load_mapping_file(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open() as handle:
            raw = json.load(handle)
    else:
        raw = toml.load(path)
    return raw


SAMPLE_ORDER_RESERVED_KEYS = ("delta",)


def load_sample_order(
    path: str | Path,
    num_tracks: int,
) -> Tuple[Dict[str, List[int]], Dict[str, Tuple[str, str]]]:
    """Load a flat sample-order mapping: group name -> list of track indices.

    The file (JSON or TOML) may contain an optional ``[delta]`` table defining
    explicit contrast pairs: ``name = ["lhs_group", "rhs_group"]``. Group order
    is preserved (it drives plot channel order). ``delta`` is a reserved key.

    Returns:
        (groups, delta_pairs) where groups is {name: [indices]} and delta_pairs
        is {name: (lhs_group, rhs_group)}.
    """
    raw = load_mapping_file(path)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Sample order file must contain a mapping, got {type(raw).__name__}.")

    delta_raw = raw.pop("delta", {}) or {}
    if not isinstance(delta_raw, Mapping):
        raise ValueError(f"[delta] table must be a mapping, got {type(delta_raw).__name__}.")

    reserved = [k for k in raw if str(k) in SAMPLE_ORDER_RESERVED_KEYS]
    if reserved:
        raise ValueError(f"Reserved group names cannot be used: {reserved}")

    groups: Dict[str, List[int]] = {}
    for name, indices in raw.items():
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"Sample order group {name!r} must be a non-empty list of track indices.")
        idx_list = [int(x) for x in indices]
        out_of_range = [x for x in idx_list if x < 0 or x >= num_tracks]
        if out_of_range:
            raise ValueError(
                f"Sample order group {name!r} has track indices outside [0, {num_tracks}): {out_of_range}"
            )
        groups[str(name)] = idx_list

    if not groups:
        raise ValueError(f"Sample order file defines no groups: {path}")

    delta_pairs: Dict[str, Tuple[str, str]] = {}
    for name, pair in delta_raw.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Delta pair {name!r} must be [lhs_group, rhs_group], got {pair!r}.")
        lhs, rhs = str(pair[0]), str(pair[1])
        missing = [g for g in (lhs, rhs) if g not in groups]
        if missing:
            raise ValueError(f"Delta pair {name!r} references unknown groups: {missing}")
        delta_pairs[str(name)] = (lhs, rhs)

    return groups, delta_pairs


def load_regions(
    config: Mapping[str, Any],
    *,
    bed_path: Optional[str | Path] = None,
    limit: Optional[int] = None,
    strand_mode: bool = False
) -> pd.DataFrame:
    import pyfaidx

    if bed_path is not None:
        bed_file = str(bed_path)
    else:
        bed_file = str(config["gene_bed"])
        if not os.path.isabs(bed_file):
            bed_file = os.path.join(str(config["training_data_dir"]), bed_file)

    try:
        if strand_mode:
            df = pd.read_csv(bed_file, sep="\t", header=None, names=["chrom", "start", "end", "id", "type", "strand"])
        else:
            df = pd.read_csv(bed_file, sep="\t", header=None, names=["chrom", "start", "end", "id", "type"])
    except Exception as e:
        print(f"Error in reading bed file: {e}")
        raise e

    faidx = pyfaidx.Fasta(str(config["fasta_path"]))
    
    try:
        regions = load_Data(df, faidx, int(config["TSS_up"]), int(config["TSS_down"]), strand_mode=strand_mode)
    finally:
        faidx.close()

    if limit is not None:
        regions = regions.iloc[:limit].copy()

    return regions.reset_index(drop=True)


def make_dataloader(
    config: Mapping[str, Any],
    tokenizer,
    regions: pd.DataFrame,
    *,
    batch_size: int,
    num_workers: Optional[int] = None,
):
    from torch.utils.data import DataLoader

    bigwig_paths = [
        path if os.path.isabs(path) else os.path.join(str(config["training_data_dir"]), path)
        for path in config["bigwig_files"]
    ]
    dataset = GenomeBigWigDataset(
        fasta_path=str(config["fasta_path"]),
        bigwig_path_list=bigwig_paths,
        chrom_regions=regions,
        sequence_length=int(config["sequence_length"]),
        tokenizer=tokenizer,
        transform_fn=transform_fn,
        keep_target_center_fraction=float(config["keep_target_center_fraction"]),
        track_label_list=config.get("track_label_list"),
        num_samples=len(regions),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.get("num_workers", 0) if num_workers is None else num_workers),
    )


@torch.no_grad()
def predict_tokens(
    model,
    tokens: torch.Tensor,
    device: str,
    *,
    use_bfloat16: bool = True,
    return_outputs: bool = False,
) -> torch.Tensor | Dict[str, Any]:
    """
    return model all outputs when return_outputs=True, 
    otherwise return bigwig tracks logits.
    """
    tokens = tokens.to(device)
    if device.startswith("cuda") and use_bfloat16:
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(tokens, mode="infer", return_dict=True)
    else:
        outputs = model(tokens, mode="infer", return_dict=True)
    if return_outputs:
        return outputs
    return outputs["bigwig_tracks_logits"]


def track_mean(logits: torch.Tensor, track_indices: Sequence[int]) -> torch.Tensor:
    return logits[..., list(track_indices)].mean(dim=-1)


def sanitize_sequence(sequence: str) -> str:
    sequence = sequence.upper()
    return re.sub(r"[^ACGT]", "N", sequence)


def mutate_window(
    sequence: str,
    start: int,
    end: int,
    *,
    strategy: str,
    rng: np.random.Generator,
) -> str:
    start = max(0, start)
    end = min(len(sequence), end)
    if start >= end:
        return sequence
    chars = list(sequence)
    window = chars[start:end]
    if strategy == "shuffle":
        rng.shuffle(window)
        chars[start:end] = window
    elif strategy == "mask_n":
        chars[start:end] = ["N"] * (end - start)
    elif strategy == "random":
        chars[start:end] = rng.choice(DNA_ALPHABET, size=end - start).tolist()
    else:
        raise ValueError(f"Unsupported mutation strategy: {strategy}")
    return "".join(chars)


def tokenize_sequences(tokenizer, sequences: Sequence[str], sequence_length: int) -> torch.Tensor:
    batch = tokenizer(
        list(sequences),
        padding="max_length",
        truncation=True,
        max_length=sequence_length,
        return_tensors="pt",
    )
    return batch["input_ids"]


def read_fasta_sequence(fasta, chrom: str, start: int, end: int) -> str:
    start = max(0, int(start))
    end = max(start, int(end))
    return sanitize_sequence(fasta[chrom][start:end].seq)


def flatten_numeric(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def minmax(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    lo = vals.min()
    hi = vals.max()
    if hi <= lo:
        return pd.Series(np.zeros(len(vals)), index=series.index)
    return (vals - lo) / (hi - lo)


def write_bed(df: pd.DataFrame, path: str | Path, columns: Sequence[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.loc[:, list(columns)].to_csv(path, sep="\t", header=False, index=False)


def parse_weights(raw: Optional[str], default: Mapping[str, float]) -> Dict[str, float]:
    if raw is None:
        return dict(default)
    if os.path.exists(raw):
        path = Path(raw)
        if path.suffix.lower() == ".json":
            with path.open() as handle:
                data = json.load(handle)
        else:
            data = toml.load(path)
        return {str(k): float(v) for k, v in data.items()}
    weights = {}
    for item in raw.split(","):
        key, value = item.split("=", 1)
        weights[key.strip()] = float(value)
    return weights


def iter_chunks(items: Sequence[Any], chunk_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def sliding_mask_windows(
    seq_length: int,
    strand: str,
    scan_uplen: int,
    scan_downlen: int,
    window_size: int,
    step: int,
    *,
    max_windows: Optional[int] = None,
) -> List[Tuple[int, int]]:
    if window_size <= 0 or step <= 0:
        raise ValueError("window_size and step must be positive.")
    
    windows: List[Tuple[int, int]] = []
    TSS = seq_length // 2

    if strand == "+":
        start = TSS - scan_uplen
        end = TSS + scan_downlen
    elif strand == "-":
        start = TSS - scan_downlen
        end = TSS + scan_uplen
    
    assert start > 0 and end <= seq_length, f"Invalid start interval [{start}, {end})."
    while start + window_size <= end:
        windows.append((start, start + window_size))
        if max_windows is not None and len(windows) >= max_windows:
            break
        start += step

    windows = sorted(windows, key=lambda x: x[0])
    return windows


def load_mask_intervals_json(path: str | Path) -> Dict[str, List[Tuple[int, int]]]:
    raw = load_mapping_file(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Mask interval JSON must be a dict keyed by region id, got {type(raw).__name__}.")
    parsed: Dict[str, List[Tuple[int, int]]] = {}
    for region_id, intervals in raw.items():
        if not isinstance(intervals, list):
            raise ValueError(f"Intervals for {region_id!r} must be a list, got {type(intervals).__name__}.")
        region_windows: List[Tuple[int, int]] = []
        for item in intervals:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Interval for {region_id!r} must be [start, end), got {item!r}.")
            start, end = int(item[0]), int(item[1])
            if start >= end:
                raise ValueError(f"Interval for {region_id!r} must satisfy start < end, got [{start}, {end}).")
            region_windows.append((start, end))
        parsed[str(region_id)] = region_windows
    return parsed
