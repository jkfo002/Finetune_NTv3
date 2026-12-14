#!/usr/bin/env python3
"""02b_residual_score.py — 时间点差分 saliency: R = grad_T − grad_C.

输入是 02_saliency_map.py 对同一 regions bed 跑出的两个 arm (T 侵染 track 与
C 对照 track, 仅 --track-indices 不同) 的输出目录, 逐元素相减得到带符号残差:

    R = grad_T − grad_C    (等价于对 log S_T − log S_C 的对比分数求导)

残差保留正负号: 正 = 该碱基推高 T−C 表达差 (处理激活语法), 负 = 压低
(处理抑制语法)。输出目录结构与 02 一致 (gradients/embeddings/saliency_chunk
三件套), 可直接作为 tfmodisco.py 的 --input_dir, 挖出的 pattern 即
"T 处理响应 motif"; pos_patterns / neg_patterns 分别对应激活 / 抑制驱动。

一致性约定
----------
* 两个 arm 必须来自同一 regions bed: 脚本校验 saliency_chunk CSV 逐行一致;
* onehot 只取决于序列, 与 track 无关 —— 默认从 T 臂复制, 并分块校验两臂
  embedding 逐元素相等 (--no-verify 跳过校验);
* 分块 mmap 运算, 内存占用 ~1GB。

用法 (在 Finetune_NTv3 下):
    pixi run -e training python script/cre_pipeline/02b_residual_score.py \
        --timepoint T3 \
        --t-dir  .../saliency/timepoint_spec/T3/t \
        --c-dir  .../saliency/timepoint_spec/T3/c \
        --out-dir .../saliency/timepoint_spec/T3/residual
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_ROWS = 1 << 18  # 每次 262144 行 (行 = 4 通道), 约 4MB/块


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timepoint", required=True, help="时间点标签 (如 T3), 仅用于日志与 run config")
    p.add_argument("--t-dir", required=True, help="侵染 arm 输出目录 (02_saliency_map.py)")
    p.add_argument("--c-dir", required=True, help="对照 arm 输出目录")
    p.add_argument("--out-dir", required=True, help="残差输出目录 (可直接喂 tfmodisco.py)")
    p.add_argument("--no-verify", action="store_true", help="跳过两臂 embedding 一致性校验")
    return p.parse_args()


def keyed(d: str, prefix: str, ext: str) -> dict[int, Path]:
    files = {}
    for f in glob.glob(str(Path(d) / f"{prefix}_*.{ext}")):
        m = re.match(rf"^{prefix}_(\d+)\.{ext}$", Path(f).name)
        if m:
            files[int(m.group(1))] = Path(f)
    return files


def main():
    t0 = _dt.datetime.now()
    args = parse_args()
    t_dir, c_dir, out_dir = Path(args.t_dir), Path(args.c_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grads_t, grads_c = keyed(str(t_dir), "gradients_ordered", "npy"), keyed(str(c_dir), "gradients_ordered", "npy")
    emb_t, emb_c = keyed(str(t_dir), "embeddings_ordered", "npy"), keyed(str(c_dir), "embeddings_ordered", "npy")
    csv_t, csv_c = keyed(str(t_dir), "saliency_chunk", "csv"), keyed(str(c_dir), "saliency_chunk", "csv")
    if not grads_t:
        raise SystemExit(f"T 臂目录无 gradients_ordered_*.npy: {t_dir}")
    if grads_t.keys() != grads_c.keys() or emb_t.keys() != emb_c.keys() or csv_t.keys() != csv_c.keys():
        raise SystemExit(
            f"两臂 chunk 集合不一致: grads {sorted(grads_t)} vs {sorted(grads_c)}; "
            f"emb {sorted(emb_t)} vs {sorted(emb_c)}; csv {sorted(csv_t)} vs {sorted(csv_c)}"
        )

    # CSV 必须逐行一致 (同一 regions bed 的两臂)
    for cid in csv_t:
        a = pd.read_csv(csv_t[cid])
        b = pd.read_csv(csv_c[cid])
        if not a.equals(b):
            raise SystemExit(f"chunk {cid} 的 saliency_chunk CSV 两臂不一致 — 确认两臂用了同一 regions bed")

    print(f"[{args.timepoint}] {len(grads_t)} 个 chunk, 残差 R = grad_T − grad_C", flush=True)
    for cid in sorted(grads_t):
        gt = np.load(grads_t[cid], mmap_mode="r")
        gc = np.load(grads_c[cid], mmap_mode="r")
        if gt.shape != gc.shape:
            raise SystemExit(f"chunk {cid} 两臂梯度形状不一致: {gt.shape} vs {gc.shape}")
        out = np.lib.format.open_memmap(
            out_dir / f"gradients_ordered_{cid}.npy", mode="w+", dtype=np.float32, shape=gt.shape
        )
        for lo in range(0, gt.shape[0], BLOCK_ROWS):
            hi = min(lo + BLOCK_ROWS, gt.shape[0])
            out[lo:hi] = gt[lo:hi].astype(np.float32) - gc[lo:hi].astype(np.float32)
        out.flush()
        del out, gt, gc
        print(f"    chunk {cid}: 残差完成", flush=True)

    # embeddings: 序列 one-hot 与 track 无关, 从 T 臂取; 校验两臂逐元素相等
    if not args.no_verify:
        print("校验两臂 embedding 一致 (同一 bed 应完全相同) ...", flush=True)
        for cid in sorted(emb_t):
            et = np.load(emb_t[cid], mmap_mode="r")
            ec = np.load(emb_c[cid], mmap_mode="r")
            if et.shape != ec.shape:
                raise SystemExit(f"chunk {cid} 两臂 embedding 形状不一致")
            for lo in range(0, et.shape[0], BLOCK_ROWS):
                hi = min(lo + BLOCK_ROWS, et.shape[0])
                if not np.array_equal(et[lo:hi], ec[lo:hi]):
                    raise SystemExit(f"chunk {cid} 两臂 embedding 内容不一致 (行 {lo}..{hi})")
            del et, ec
    for cid in sorted(emb_t):
        shutil.copyfile(emb_t[cid], out_dir / f"embeddings_ordered_{cid}.npy")
    for cid in sorted(csv_t):
        shutil.copyfile(csv_t[cid], out_dir / f"saliency_chunk_{cid}.csv")

    (out_dir / "residual_run_config.json").write_text(
        json.dumps(
            {
                "timepoint": args.timepoint,
                "t_dir": str(t_dir),
                "c_dir": str(c_dir),
                "definition": "R = grad_T − grad_C (signed, 4-channel); 一行 = 一个碱基的 4 通道残差",
                "n_chunks": len(grads_t),
                "embedding_verified": not args.no_verify,
                "timestamp": t0.isoformat(),
            },
            ensure_ascii=False, indent=2,
        )
    )
    print(
        f"完成 ({(_dt.datetime.now() - t0).total_seconds():.0f}s): {out_dir}\n"
        f"下一步: tfmodisco.py --input_dir {out_dir} --output_dir {out_dir}/tfmodisco ...",
        flush=True,
    )


if __name__ == "__main__":
    main()
