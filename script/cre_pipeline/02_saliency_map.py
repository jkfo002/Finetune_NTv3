#!/usr/bin/env python3
"""Step 6: compute gradient saliency maps for CRE regions (MoE-compatible).

--exon 选项 (Borzoi 式 exon-aggregated coverage gradient): 打分标量不再是
整个窗口的 logits 总和, 而是仅统计该转录本注释 exon 位点上的预测值 ——
backward 目标变为 log(exon 限制、track 归一化的 sum)。约定与
01_model_validation_gene_expression.py 完全一致:
  * exon 从 GTF 解析 (1-based closed -> 0-based half-open, 合并重叠);
  * 窗口覆盖基因组 0-based [region_start-1, region_end-1);
  * 仅中心监督区 (keep_target_center_fraction=0.75, crop 38400bp) 内的
    exon 位点计入;
  * exon 未完整落入监督区的 region 默认跳过 (--keep-partial 保留, mask
    裁剪到监督区); 无 GTF 注解的 region 跳过。
与 --saliency-region 互斥。"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyfaidx
from tqdm import tqdm

from common import (
    add_model_args,
    add_sample_order_args,
    ensure_dir,
    load_regions,
    load_model_for_inference,
    load_project_config,
    load_sample_order,
    sanitize_sequence,
    save_json,
)
from model.decorator import NUC_CONFIG
from model.head import SaliencyComputer


def _load_exon_helpers():
    """从 01_model_validation_gene_expression.py 复用 parse_gtf / build_exon_mask."""
    helper_path = Path(__file__).resolve().parent / "01_model_validation_gene_expression.py"
    spec = importlib.util.spec_from_file_location(
        "model_validation_gene_expression", helper_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_gtf, mod.build_exon_mask


def parse_track_indices(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    out: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    return out if out else None


def parse_region(raw: Optional[str]) -> Optional[Tuple[int, int]]:
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError("--saliency-region must be formatted as start:end")
    start_str, end_str = raw.split(":", 1)
    start, end = int(start_str), int(end_str)
    if start < 0 or end <= start:
        raise ValueError(f"Invalid saliency region [{start}, {end}).")
    return start, end


def resolve_saliency_tracks(
    config: Dict,
    sample_order_path: Optional[str],
    score_group: Optional[str],
    track_indices_raw: Optional[str],
) -> Optional[List[int]]:
    if score_group and track_indices_raw:
        raise ValueError("Use either --score-group or --track-indices, not both.")
    if score_group:
        if not sample_order_path:
            raise ValueError("--score-group requires --sample-order.")
        groups, _ = load_sample_order(sample_order_path, int(config["num_tracks"]))
        if score_group not in groups:
            raise ValueError(f"Unknown score group {score_group!r}. Available: {sorted(groups)}")
        return list(groups[score_group])
    return parse_track_indices(track_indices_raw)


def extract_region_sequence(fasta, chrom: str, region_start: int, region_end: int) -> str:
    # Keep coordinate semantics consistent with GenomeBigWigDataset (1-based region fields).
    seq = fasta[chrom][region_start - 1 : region_end - 1].seq
    return sanitize_sequence(str(seq))


def flush_chunk(
    output_dir: Path,
    chunk_id: int,
    gradients: List[np.ndarray],
    onehots: List[np.ndarray],
    rows: List[Dict],
    save_onehot: bool,
) -> None:
    if not gradients:
        return
    grad_concat = np.concatenate(gradients, axis=0)
    np.save(output_dir / f"gradients_ordered_{chunk_id}.npy", grad_concat)
    if save_onehot:
        onehot_concat = np.concatenate(onehots, axis=0)
        np.save(output_dir / f"embeddings_ordered_{chunk_id}.npy", onehot_concat)
    pd.DataFrame(rows).to_csv(output_dir / f"saliency_chunk_{chunk_id}.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_sample_order_args(parser, required=False)
    parser.add_argument("--regions-bed", default=None, help="Optional BED regions. Defaults to config gene_bed.")
    parser.add_argument("--output-dir", default="results/saliency")
    parser.add_argument("--strand-mode", action="store_true", help="Use strand mode to load regions.")
    parser.add_argument("--limit-regions", type=int, default=None)
    parser.add_argument(
        "--track-indices",
        default=None,
        help="Comma-separated track indices used for saliency score (e.g. 0,1,2).",
    )
    parser.add_argument(
        "--score-group",
        default=None,
        help="Use indices from a score group key (e.g. RNA::24::infect).",
    )
    parser.add_argument(
        "--saliency-region",
        default=None,
        help="Optional logits subregion as start:end before score aggregation.",
    )
    parser.add_argument(
        "--exon",
        action="store_true",
        help="仅在注释 exon 位点上聚合 logits 后打分 (Borzoi 式 exon coverage "
             "梯度); 与 --saliency-region 互斥; 需要提供 --exon-gtf。",
    )
    parser.add_argument(
        "--exon-gtf",
        default=None,
        help="exon 注释 GTF; transcript_id 必须与 regions bed 的 id 一致。",
    )
    parser.add_argument(
        "--keep-partial",
        action="store_true",
        help="保留 exon 未完整落入中心监督区的 region (默认跳过; 保留时 mask "
             "裁剪到监督区内)。",
    )
    parser.add_argument("--chunk-size", type=int, default=8000, help="Regions per saved chunk.")
    parser.add_argument(
        "--save-onehot",
        action="store_true",
        default=True,
        help="Save one-hot embeddings alongside gradients.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    if not args.overwrite and any(output_dir.glob("gradients_ordered_*.npy")):
        raise FileExistsError(f"Saliency outputs already exist in {output_dir}; pass --overwrite to replace them.")

    config = load_project_config(args.config)
    keep_target_center_fraction = float(config.get("keep_target_center_fraction", 0.75))
    selected_tracks = resolve_saliency_tracks(
        config,
        args.sample_order,
        args.score_group,
        args.track_indices,
    )
    saliency_region = parse_region(args.saliency_region)
    if args.exon and saliency_region is not None:
        raise ValueError("--exon 与 --saliency-region 互斥: exon 聚合自带空间限制。")
    if args.exon and not args.exon_gtf:
        raise ValueError("--exon 需要 --exon-gtf (含 exon 记录的 GTF)。")
    parse_gtf = build_exon_mask = None
    exons_by_tid = None
    if args.exon:
        parse_gtf, build_exon_mask = _load_exon_helpers()
        exons_by_tid, _ = parse_gtf(args.exon_gtf)
        print(f"[exon] GTF 转录本数: {len(exons_by_tid)}", flush=True)

    model, tokenizer, device = load_model_for_inference(
        config,
        args.ckpt,
        args.device,
        compile_model=args.compile_model,
        strict=args.strict,
    )
    saliency_computer = SaliencyComputer(
        model=model,
        tokenizer=tokenizer,
        sequence_length=int(config["sequence_length"]),
        track_indices=selected_tracks,
        device=device,
        region=saliency_region,
    )

    if args.regions_bed is None:
        print(f"Trying to load region bed from config toml {config['gene_bed']}")
        if config.get('gene_bed') is None:
            raise ValueError(f"No region were detected from both {args.regions_bed} and {args.config}")
    regions = load_regions(config, bed_path=args.regions_bed, limit=args.limit_regions, strand_mode=args.strand_mode)
    print(f"Loading regions from {args.regions_bed} in strand mode: {args.strand_mode}")

    fasta = pyfaidx.Fasta(str(config["fasta_path"]))
    gradients_chunk: List[np.ndarray] = []
    onehots_chunk: List[np.ndarray] = []
    rows_chunk: List[Dict] = []
    row_cursor = 0
    chunk_id = 0

    try:
        n_skip_no_exon = n_skip_partial = n_skip_empty = 0
        for idx, row in tqdm(regions.iterrows(), total=len(regions), desc="Saliency regions"):
            chrom = str(row["chrom"])
            region_start = int(row["region_start"])
            region_end = int(row["region_end"])
            region_id = str(row.get("id", f"region_{idx:06d}"))
            sequence = extract_region_sequence(fasta, chrom, region_start, region_end)
            if not sequence:
                continue

            # --exon: 构建该转录本的 exon mask (与 01 的监督区/crop 约定一致)
            exon_mask = None
            n_exon_bases = -1
            if args.exon:
                transcript_exons = exons_by_tid.get(region_id)
                if transcript_exons is None:
                    n_skip_no_exon += 1
                    continue
                win0 = region_start - 1
                crop_offset = int((region_end - region_start) * (1 - keep_target_center_fraction) // 2)
                crop_len = (region_end - region_start) - 2 * crop_offset
                exon_full = bool(
                    (min(s for s, _ in transcript_exons) - win0) >= crop_offset
                    and (max(e for _, e in transcript_exons) - win0) <= crop_offset + crop_len
                )
                if not exon_full and not args.keep_partial:
                    n_skip_partial += 1
                    continue
                exon_mask = build_exon_mask(
                    transcript_exons, region_start, region_end, crop_offset, crop_len
                )
                n_exon_bases = int(exon_mask.sum())
                if n_exon_bases == 0:
                    n_skip_empty += 1
                    continue

            gradients, one_hots = saliency_computer.compute_saliency(
                sequence=sequence, exon_mask=exon_mask
            )
            # Select nucleotide channels in the canonical A/C/G/T order.
            gradients_nt = gradients[:, NUC_CONFIG.ACGT_IDX]
            one_hots_nt = one_hots[:, NUC_CONFIG.ACGT_IDX]

            gradients_chunk.append(gradients_nt)
            if args.save_onehot:
                onehots_chunk.append(one_hots_nt)

            rows_chunk.append(
                {
                    "chunk_id": chunk_id,
                    "region_index": int(idx),
                    "region_id": region_id,
                    "chrom": chrom,
                    "region_start": region_start,
                    "region_end": region_end,
                    "row_start": row_cursor,
                    "row_end": row_cursor + gradients_nt.shape[0],
                    "n_exon_bases": n_exon_bases,
                }
            )
            row_cursor += gradients_nt.shape[0]

            if len(gradients_chunk) >= args.chunk_size:
                flush_chunk(output_dir, chunk_id, gradients_chunk, onehots_chunk, rows_chunk, args.save_onehot)
                gradients_chunk = []
                onehots_chunk = []
                rows_chunk = []
                row_cursor = 0
                chunk_id += 1
    finally:
        fasta.close()

    flush_chunk(output_dir, chunk_id, gradients_chunk, onehots_chunk, rows_chunk, args.save_onehot)

    save_json(
        {
            "config": args.config,
            "ckpt": args.ckpt,
            "sample_order": args.sample_order,
            "score_group": args.score_group,
            "track_indices": selected_tracks,
            "saliency_region": list(saliency_region) if saliency_region else None,
            "sequence_length": int(config["sequence_length"]),
            "chunk_size": args.chunk_size,
            "save_onehot": bool(args.save_onehot),
            "num_regions": int(len(regions)),
            "exon_aggregation": bool(args.exon),
            "exon_gtf": args.exon_gtf,
            "keep_partial": bool(args.keep_partial),
            "keep_target_center_fraction": keep_target_center_fraction,
            "n_skipped_no_exon_in_gtf": n_skip_no_exon,
            "n_skipped_partial": n_skip_partial,
            "n_skipped_empty_mask": n_skip_empty,
            "output_dir": str(output_dir),
        },
        output_dir / "saliency_run_config.json",
    )
    print(f"Saved saliency outputs to {output_dir}")
    if args.exon:
        print(
            f"[exon] 跳过统计: 无GTF注解 {n_skip_no_exon}, exon未完整落入监督区 "
            f"{n_skip_partial}, 监督区内exon为空 {n_skip_empty}",
            flush=True,
        )


if __name__ == "__main__":
    main()
