#!/usr/bin/env python3
"""Per-transcript exon mean coverage and T/C fold change (Borzoi-style gene expression).

对每个 region(=一条转录本, bed 的 id 即 GTF 的 transcript_id):
  1. 取该转录本自己的 exon 集合, 映射到窗口预测坐标 (k=0.75 中心裁剪后);
  2. 逐 track 计算 exon 区域内的平均 coverage (预测与真实各一份);
  3. 按 sample_order 组聚合重复 track;
  4. 每个时间点计算 fold change: FC = (mean_T + eps) / (mean_C + eps)。

两个空间同时输出:
  - transformed: 模型/target 原生空间 (RNA 为 x^0.75)
  - raw:         逆变换还原空间 (x^(1/0.75), 接近原始 coverage / DESeq2 口径)

只输出每基因长表, FC 的跨基因比较留给下游脚本。
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import (
    add_dataloader_args,
    add_model_args,
    add_sample_order_args,
    ensure_dir,
    load_regions,
    load_model_for_inference,
    load_project_config,
    load_sample_order,
    make_dataloader,
    predict_tokens,
    save_json,
)


def parse_gtf(gtf_path: str) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, Tuple[str, str]]]:
    """解析 GTF: 每条转录本的 exon (0-based half-open) 与 (gene_id, gene_name)。"""
    exons: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    genes: Dict[str, Tuple[str, str]] = {}
    with open(gtf_path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            tid_m = re.search(r'transcript_id "([^"]+)"', f[8])
            if tid_m is None:
                continue
            tid = tid_m.group(1)
            if f[2] == "exon":
                # GTF 1-based closed -> 0-based half-open
                exons[tid].append((int(f[3]) - 1, int(f[4])))
            elif f[2] == "transcript":
                gid_m = re.search(r'gene_id "([^"]+)"', f[8])
                gname_m = re.search(r'gene_name "([^"]+)"', f[8])
                genes[tid] = (
                    gid_m.group(1) if gid_m else "",
                    gname_m.group(1) if gname_m else "",
                )

    merged: Dict[str, List[Tuple[int, int]]] = {}
    for tid, intervals in exons.items():
        out: List[Tuple[int, int]] = []
        for s, e in sorted(set(intervals)):
            if out and s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        merged[tid] = out
    return merged, genes


def build_exon_mask(
    exons: List[Tuple[int, int]],
    region_start: int,
    region_end: int,
    crop_offset: int,
    crop_len: int,
) -> np.ndarray:
    """把基因组 exon 坐标映射到窗口预测坐标, 返回长度 crop_len 的布尔掩码。

    窗口覆盖基因组 0-based [region_start-1, region_end-1) (与 GenomeBigWigDataset
    的 fasta/h5 切片一致), 预测/目标数组是该窗口中心 crop_len bp。
    链方向不翻转: 窗口与信号始终为基因组正向坐标。
    """
    mask = np.zeros(crop_len, dtype=bool)
    win0 = region_start - 1
    for gs, ge in exons:
        s = max(gs - win0, crop_offset)
        e = min(ge - win0, crop_offset + crop_len)
        if s < e:
            mask[s - crop_offset : e - crop_offset] = True
    return mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_sample_order_args(parser, required=True)
    add_dataloader_args(parser)
    parser.add_argument("--regions-bed", default=None, help="Optional BED regions. Defaults to config gene_bed.")
    parser.add_argument("--strand-mode", action="store_true", help="Use strand mode to load regions.")
    parser.add_argument("--gtf", required=True, help="GTF with exon records; transcript_id must match bed id.")
    parser.add_argument("--output-dir", default="results/gene_expression")
    parser.add_argument("--eps", type=float, default=1e-6, help="Pseudocount for FC = (mean_T+eps)/(mean_C+eps).")
    parser.add_argument(
        "--transform-power",
        type=float,
        default=0.75,
        help="Target 变换指数 p (raw = transformed**(1/p)); 仅适用于 RNA 幂变换口径。",
    )
    parser.add_argument(
        "--fc-timepoints",
        nargs="*",
        default=None,
        help="显式指定计算 FC 的时间点 (默认: sample_order 中同时存在 C{t} 与 T{t} 组的 t)。",
    )
    parser.add_argument(
        "--keep-partial",
        action="store_true",
        help="保留 crop 后未完整覆盖的转录本 (默认过滤, 仅保留全转录本位于监督区内的 region)。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)

    config = load_project_config(args.config)
    num_tracks = int(config["num_tracks"])
    score_groups, _ = load_sample_order(args.sample_order, num_tracks)
    keep = float(config["keep_target_center_fraction"])

    # FC 时间点: 显式指定, 或取 sample_order 中 C{t}/T{t} 同时存在的 t
    c_groups = {m.group(1): g for g in score_groups if (m := re.match(r"^C(\d+)$", g))}
    t_groups = {m.group(1): g for g in score_groups if (m := re.match(r"^T(\d+)$", g))}
    if args.fc_timepoints:
        pairs = [str(t) for t in args.fc_timepoints]
    else:
        pairs = sorted(set(c_groups) & set(t_groups), key=int)
    for t in pairs:
        for prefix in ("C", "T"):
            if f"{prefix}{t}" not in score_groups:
                raise ValueError(f"FC timepoint {t}: group {prefix}{t} not in sample order file.")

    exons, genes = parse_gtf(args.gtf)

    model, tokenizer, device = load_model_for_inference(
        config, args.ckpt, args.device, compile_model=args.compile_model, strict=args.strict
    )

    if args.regions_bed is None:
        print(f"Trying to load region bed from config toml {config['gene_bed']}")
        if config.get("gene_bed") is None:
            raise ValueError(f"No region were detected from both {args.regions_bed} and {args.config}")
    print(f"Loading regions from {args.regions_bed} in strand mode: {args.strand_mode}")
    regions = load_regions(config, bed_path=args.regions_bed, limit=args.limit_regions, strand_mode=args.strand_mode)

    dataloader = make_dataloader(
        config, tokenizer, regions, batch_size=args.batch_size, num_workers=args.num_workers
    )

    inv_power = 1.0 / args.transform_power
    expr_rows: List[Dict[str, Any]] = []
    fc_rows: List[Dict[str, Any]] = []
    n_no_exon_gtf = 0
    n_empty_mask = 0
    n_partial_filtered = 0
    si = 0  # DataLoader shuffle=False, 批内顺序即 regions 行序

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Gene expression"):
            preds = predict_tokens(model, batch["tokens"], device).detach().float().cpu().numpy()
            targets = batch["bigwig_targets"].detach().float().cpu().numpy()

            for i in range(preds.shape[0]):
                row = regions.iloc[si]
                si += 1
                region_id = f"{batch['chrom'][i]}_{int(batch['start'][i])}_{int(batch['end'][i])}"
                tid = str(row["id"])
                region_start = int(row["region_start"])
                region_end = int(row["region_end"])
                window_len = region_end - region_start
                crop_offset = int(window_len * (1 - keep) // 2)
                crop_len = window_len - 2 * crop_offset
                assert preds.shape[1] == crop_len, f"crop mismatch at {region_id}"

                gene_id, gene_name = genes.get(tid, ("", ""))
                transcript_exons = exons.get(tid)
                if transcript_exons is None:
                    n_no_exon_gtf += 1
                win0 = region_start - 1
                mask = (
                    build_exon_mask(transcript_exons, region_start, region_end, crop_offset, crop_len)
                    if transcript_exons
                    else np.zeros(crop_len, dtype=bool)
                )
                n_exon = int(mask.sum())
                if n_exon == 0:
                    n_empty_mask += 1

                # 转录本是否被 crop 完整覆盖 (全部 exon 位于监督区内)
                exon_total = sum(e - s for s, e in transcript_exons) if transcript_exons else 0
                exon_full = bool(
                    transcript_exons
                    and (min(s for s, _ in transcript_exons) - win0) >= crop_offset
                    and (max(e for _, e in transcript_exons) - win0) <= crop_offset + crop_len
                )
                if not args.keep_partial and not exon_full:
                    n_partial_filtered += 1
                    continue

                # 逐 track 的 exon 平均 coverage; 空掩码置 NaN
                if n_exon:
                    pred_mean_t = preds[i][mask, :].mean(axis=0)
                    true_mean_t = targets[i][mask, :].mean(axis=0)
                    # 原始空间: 先逐碱基逆变换再取 exon 平均 (非线性不可与平均交换)
                    pred_raw_bases = np.power(preds[i], inv_power)
                    true_raw_bases = np.power(targets[i], inv_power)
                    pred_mean_raw_t = pred_raw_bases[mask, :].mean(axis=0)
                    true_mean_raw_t = true_raw_bases[mask, :].mean(axis=0)
                else:
                    pred_mean_t = np.full(num_tracks, np.nan)
                    true_mean_t = np.full(num_tracks, np.nan)
                    pred_mean_raw_t = np.full(num_tracks, np.nan)
                    true_mean_raw_t = np.full(num_tracks, np.nan)

                base = {
                    "region_id": region_id,
                    "transcript_id": tid,
                    "gene_id": gene_id,
                    "gene_name": gene_name,
                    "n_exon_bases": n_exon,
                    "exon_total_bases": exon_total,
                    "exon_full_in_crop": exon_full,
                }
                for group, tracks in score_groups.items():
                    idx = list(tracks)
                    expr_rows.append({
                        **base,
                        "group": group,
                        "exon_mean_pred": float(np.nanmean(pred_mean_t[idx])),
                        "exon_mean_true": float(np.nanmean(true_mean_t[idx])),
                        "exon_mean_pred_raw": float(np.nanmean(pred_mean_raw_t[idx])),
                        "exon_mean_true_raw": float(np.nanmean(true_mean_raw_t[idx])),
                    })

                for t in pairs:
                    t_tracks = list(score_groups[f"T{t}"])
                    c_tracks = list(score_groups[f"C{t}"])
                    mt, mc = float(np.nanmean(pred_mean_t[t_tracks])), float(np.nanmean(pred_mean_t[c_tracks]))
                    tt, tc = float(np.nanmean(true_mean_t[t_tracks])), float(np.nanmean(true_mean_t[c_tracks]))
                    mt_raw, mc_raw = float(np.nanmean(pred_mean_raw_t[t_tracks])), float(np.nanmean(pred_mean_raw_t[c_tracks]))
                    tt_raw, tc_raw = float(np.nanmean(true_mean_raw_t[t_tracks])), float(np.nanmean(true_mean_raw_t[c_tracks]))
                    fc_rows.append({
                        **base,
                        "timepoint": t,
                        "fc_pred": (mt + args.eps) / (mc + args.eps),
                        "fc_true": (tt + args.eps) / (tc + args.eps),
                        "log2fc_pred": float(np.log2((mt + args.eps) / (mc + args.eps))),
                        "log2fc_true": float(np.log2((tt + args.eps) / (tc + args.eps))),
                        "fc_pred_raw": (mt_raw + args.eps) / (mc_raw + args.eps),
                        "fc_true_raw": (tt_raw + args.eps) / (tc_raw + args.eps),
                        "log2fc_pred_raw": float(np.log2((mt_raw + args.eps) / (mc_raw + args.eps))),
                        "log2fc_true_raw": float(np.log2((tt_raw + args.eps) / (tc_raw + args.eps))),
                    })

    assert si == len(regions), f"processed {si} regions != {len(regions)}"

    expr_df = pd.DataFrame(expr_rows)
    fc_df = pd.DataFrame(fc_rows)
    expr_path = output_dir / "gene_exon_expression_long.csv"
    fc_path = output_dir / "gene_foldchange_long.csv"
    expr_df.to_csv(expr_path, index=False, float_format="%.6f")
    fc_df.to_csv(fc_path, index=False, float_format="%.6f")

    save_json(
        {
            "config": args.config,
            "ckpt": args.ckpt,
            "sample_order": args.sample_order,
            "gtf": args.gtf,
            "regions_bed": args.regions_bed,
            "strand_mode": bool(args.strand_mode),
            "eps": args.eps,
            "transform_power": args.transform_power,
            "keep_target_center_fraction": keep,
            "fc_timepoints": pairs,
            "score_groups": score_groups,
            "n_regions": int(len(regions)),
            "keep_partial": bool(args.keep_partial),
            "n_missing_in_gtf": n_no_exon_gtf,
            "n_empty_exon_mask": n_empty_mask,
            "n_partial_filtered": n_partial_filtered,
            "n_output_regions": int(si - n_no_exon_gtf - n_partial_filtered),
        },
        output_dir / "gene_expression_run_config.json",
    )

    print(
        f"regions: {len(regions)}  missing_in_gtf: {n_no_exon_gtf}  "
        f"empty_exon_mask: {n_empty_mask}  partial_filtered: {n_partial_filtered} "
        f"output_regions: {si - n_no_exon_gtf - n_partial_filtered}"
    )
    print(f"Saved: {expr_path}")
    print(f"Saved: {fc_path}")


if __name__ == "__main__":
    main()
