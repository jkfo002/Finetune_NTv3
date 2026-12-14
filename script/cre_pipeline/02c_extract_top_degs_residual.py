#!/usr/bin/env python3
"""02c_extract_top_degs_residual.py — 按时间点选取 |log2FC| top-N 基因并抽取残差.

从时间点残差目录 (02b_residual_score.py 的输出) 中, 选取该时间点 DEG 表里
|log2FC| 最大的前 N 个基因, 把它们的残差/onehot/元数据抽取成一个新的、
可直接喂 tfmodisco.py 的输入目录.

选择池 = 残差目录中实际存在的 region (即 high_expr bed − exon 过滤后的
基因)。DEG 表里 |lfc| 更大但不在残差中的基因无法参与 (没有梯度可用),
其数量会在摘要中报告。

输出 (--out-dir, 建议为 {TP}/modisco/input_top1000):
  gradients_ordered_0.npy    选中 region 的残差 (按 |lfc| 降序排列)
  embeddings_ordered_0.npy   对应 onehot (从残差目录复制, 与 track 无关)
  saliency_chunk_0.csv       【给 modisco】逗号分隔, 仅含 tfmodisco.py 需要的
                             8 列 (与 02_saliency_map.py 输出格式逐列一致)
  selected_regions_meta.tsv  【存档】Tab 分隔, 选中 region 的表达量与筛选信息
                             (abs_lfc, lfc_rank, log2FC, updown, n_exon_bases)
  selection_top{n}.tsv       top-N 基因清单 (含落选标记)
  selection_summary.json     选择摘要 (请求 N / 实际选中 / 池大小等)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_ROWS = 1 << 18


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timepoint", required=True)
    p.add_argument("--deg-csv", required=True,
                   help="时间点特异 DEG 表 (列: gene, group, log2FoldChange, updown, ...)")
    p.add_argument("--residual-dir", required=True, help="02b 输出的残差目录")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--top-n", type=int, default=1000)
    return p.parse_args()


def keyed(d: Path, prefix: str, ext: str) -> dict[int, Path]:
    files = {}
    for f in glob.glob(str(d / f"{prefix}_*.{ext}")):
        m = re.match(rf"^{prefix}_(\d+)\.{ext}$", Path(f).name)
        if m:
            files[int(m.group(1))] = Path(f)
    return files


def main():
    t0 = _dt.datetime.now()
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.residual_dir)

    # ---------- 1. DEG 表: 该时间点按 |lfc| 排序 ----------
    deg = pd.read_csv(args.deg_csv)
    sub = deg[deg["group"] == args.timepoint].copy()
    sub["abs_lfc"] = sub["log2FoldChange"].abs()
    sub = sub.sort_values("abs_lfc", ascending=False, kind="stable").drop_duplicates("gene")
    sub = sub.reset_index(drop=True)
    sub["rank"] = np.arange(1, len(sub) + 1)
    print(f"[{args.timepoint}] DEG 表: {len(sub)} 个基因 (去重后), 请求 top {args.top_n}", flush=True)

    # ---------- 2. 残差目录的可用 region ----------
    csvs = keyed(res_dir, "saliency_chunk", "csv")
    if not csvs:
        raise SystemExit(f"残差目录无 saliency_chunk_*.csv: {res_dir}")
    meta = pd.concat([pd.read_csv(csvs[c]) for c in sorted(csvs)], ignore_index=True)
    pool = set(meta["region_id"])
    sel = sub[sub["gene"].isin(pool)].head(args.top_n).copy()
    n_missing = int(len(sub.head(args.top_n)) - len(sel))
    sel_set = set(sel["gene"])
    print(f"    残差可用 region: {len(pool)}; 选中 {len(sel)} (top{args.top_n} 中 {n_missing} 个无残差被跳过)",
          flush=True)
    if len(sel) == 0:
        raise SystemExit("没有可选的 region — 检查 DEG gene id 与残差 region_id 是否匹配")

    # 选中 region 的元数据行, 按 |lfc| 排序
    meta_sel = meta[meta["region_id"].isin(sel_set)].copy()
    rank_map = dict(zip(sel["gene"], sel["rank"]))
    lfc_map = dict(zip(sel["gene"], sel["abs_lfc"]))
    meta_sel["abs_lfc"] = meta_sel["region_id"].map(lfc_map)
    meta_sel["lfc_rank"] = meta_sel["region_id"].map(rank_map)
    meta_sel = meta_sel.sort_values("lfc_rank", kind="stable").reset_index(drop=True)

    # ---------- 3. 抽取 (分块 mmap 读, 顺序写入单 chunk) ----------
    grads_r = keyed(res_dir, "gradients_ordered", "npy")
    embs_r = keyed(res_dir, "embeddings_ordered", "npy")
    rows_per_region = int(meta_sel["row_end"].iloc[0] - meta_sel["row_start"].iloc[0])
    out_grad = np.lib.format.open_memmap(
        out_dir / "gradients_ordered_0.npy", mode="w+",
        dtype=np.float32, shape=(len(meta_sel) * rows_per_region, 4),
    )
    out_emb = np.lib.format.open_memmap(
        out_dir / "embeddings_ordered_0.npy", mode="w+",
        dtype=np.float32, shape=(len(meta_sel) * rows_per_region, 4),
    )
    cursor = 0
    src_by_cid = {cid: (np.load(grads_r[cid], mmap_mode="r"), np.load(embs_r[cid], mmap_mode="r"))
                  for cid in sorted(grads_r)}
    new_rows = []
    for i, m in enumerate(meta_sel.itertuples(index=False)):
        i0, i1 = int(m.row_start), int(m.row_end)
        gt, et = src_by_cid[int(m.chunk_id)]
        out_grad[cursor:cursor + rows_per_region] = np.asarray(gt[i0:i1], dtype=np.float32)
        out_emb[cursor:cursor + rows_per_region] = np.asarray(et[i0:i1], dtype=np.float32)
        new_rows.append({
            "chunk_id": 0,
            "region_index": i,
            "region_id": m.region_id,
            "chrom": m.chrom,
            "region_start": int(m.region_start),
            "region_end": int(m.region_end),
            "row_start": cursor,
            "row_end": cursor + rows_per_region,
            "abs_lfc": float(m.abs_lfc),
            "lfc_rank": int(m.lfc_rank),
            "n_exon_bases": getattr(m, "n_exon_bases", -1),
        })
        cursor += rows_per_region
    out_grad.flush()
    out_emb.flush()
    for gt, et in src_by_cid.values():
        del gt, et

    meta_df = pd.DataFrame(new_rows)

    # modisco-facing CSV: 逗号分隔 + 仅 tfmodisco.py 兼容的 8 列 (与 02 输出同构)
    modisco_cols = ["chunk_id", "region_index", "region_id", "chrom",
                    "region_start", "region_end", "row_start", "row_end"]
    meta_df[modisco_cols].to_csv(out_dir / "saliency_chunk_0.csv", index=False)

    # 表达量/筛选信息存档: Tab 分隔, 单独文件 (给 modisco 的 CSV 不含这些列)
    lfc_map_full = dict(zip(sel["gene"], sel["log2FoldChange"]))
    upd_map_full = dict(zip(sel["gene"], sel["updown"]))
    meta_df["log2FoldChange"] = meta_df["region_id"].map(lfc_map_full)
    meta_df["updown"] = meta_df["region_id"].map(upd_map_full)
    meta_df = meta_df[modisco_cols + ["abs_lfc", "lfc_rank", "log2FoldChange", "updown", "n_exon_bases"]]
    meta_df.to_csv(out_dir / "selected_regions_meta.tsv", sep="\t", index=False, float_format="%.6g")

    # ---------- 4. 选择清单与摘要 ----------
    sel_out = sel[["gene", "rank", "abs_lfc", "log2FoldChange", "updown"]].copy()
    sel_out["selected"] = sel_out["gene"].isin(sel_set)
    sel_out.to_csv(out_dir / f"selection_top{args.top_n}.tsv", sep="\t", index=False)

    summary = {
        "timepoint": args.timepoint,
        "top_n_requested": args.top_n,
        "deg_pool": int(len(sub)),
        "residual_pool": int(len(pool)),
        "n_selected": int(len(sel)),
        "n_top_missing_residual": n_missing,
        "mean_abs_lfc_selected": float(sel["abs_lfc"].mean()),
        "min_abs_lfc_selected": float(sel["abs_lfc"].min()),
        "n_up": int((sel["updown"] == 1).sum()),
        "n_down": int((sel["updown"] == -1).sum()),
        "timestamp": t0.isoformat(),
    }
    (out_dir / "selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(
        f"完成 ({(_dt.datetime.now() - t0).total_seconds():.0f}s): 选中 {len(sel)} 基因 "
        f"(up {summary['n_up']} / down {summary['n_down']}, "
        f"|lfc| 均值 {summary['mean_abs_lfc_selected']:.2f})\n"
        f"输出: {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
