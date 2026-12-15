import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from typing import Dict, List, Callable, Optional, Union, Tuple
import numpy as np
import pandas as pd
import tqdm
import toml
from lightning.pytorch import seed_everything

def load_config(config_path: str) -> Dict:
    with open(config_path, "r") as f:
        config = toml.load(f)
    return config

def init_config(config: Dict) -> Dict:
    # Set random seed
    seed_everything(config["seed"], workers=True)
    # device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config["device"] = device

    return config

def init_model(config: Dict, model_cls) -> Tuple[nn.Module, AutoTokenizer]:
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    # Create model
    init_model = model_cls(
        model_name=config["model_name"],
        num_tracks=config["num_tracks"],
        keep_target_center_fraction=config["keep_target_center_fraction"],
        head_type=config.get("head_type", "linear"),
    )

    return init_model, tokenizer


def init_moe_model(config: Dict, model_cls) -> Tuple[nn.Module, AutoTokenizer]:
    from .moe import load_moe_config

    moe_config_path = config.get("moe_config_path")
    if not moe_config_path:
        raise ValueError("MoE training requires 'moe_config_path' pointing to MOE.json.")

    moe_config = load_moe_config(moe_config_path)
    config["moe_config"] = moe_config

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    model = model_cls(
        model_name=config["model_name"],
        num_tracks=config["num_tracks"],
        moe_config=moe_config,
        keep_target_center_fraction=config["keep_target_center_fraction"],
    )
    return model, tokenizer

def _tss_regions(gene_df, TSS_region_len_up, TSS_region_len_down, strand_mode=False):
    """
    计算每个基因 TSS 上下游区域坐标（长度为 up + down）。
    strand_mode=False 时直接以 start 作为 TSS；
    strand_mode=True 时正链（"+"、"."）用 start，负链（"-"）用 end 且上下游方向相反。
    :return: (region_start, region_end)
    """
    if not strand_mode:
        tss = gene_df["start"]
        return tss - TSS_region_len_up, tss + TSS_region_len_down

    strand = gene_df["strand"]
    invalid = strand[~strand.isin(["+", "-", "."])].unique().tolist()
    if invalid:
        raise ValueError(f"Invalid strand: {invalid}. Expected '+', '-' or '.'.")

    minus = strand == "-"
    tss = gene_df["start"].where(~minus, gene_df["end"])
    up = np.where(minus, TSS_region_len_down, TSS_region_len_up)
    down = np.where(minus, TSS_region_len_up, TSS_region_len_down)
    return tss - up, tss + down


def gene_filter(gene_df, faidx, TSS_region_len_up, TSS_region_len_down, strand_mode=False):
    """
    过滤基因数据框，仅保留 TSS 上下游区域完全落在染色体范围内的基因
    :param gene_df: 基因数据框
    :param faidx: pyfaidx
    :param TSS_region_len_up: TSS区域长度 up
    :param TSS_region_len_down: TSS区域长度 down
    :param strand_mode: 是否按链方向确定 TSS
    :return: 过滤后的基因数据框
    """
    region_start, region_end = _tss_regions(
        gene_df, TSS_region_len_up, TSS_region_len_down, strand_mode
    )
    chrom_len = gene_df["chrom"].map({chrom: len(faidx[chrom]) for chrom in gene_df["chrom"].unique()})
    keep = (region_start > 0) & (region_end < chrom_len)

    return gene_df[keep]


def _drop_zero_signal_regions(regions, track_path_list, keep_target_center_fraction=1.0):
    """
    预扫描 track 信号，丢弃中心目标区间内所有 track 均为 0（NaN 视为 0）的区域。
    读取坐标与 GenomeBigWigDataset 保持一致：0-based [region_start-1, region_end-1)，
    并只检查中心裁剪后的目标区间；任一 track 出现非零值即保留该区域。
    :param regions: 含 chrom / region_start / region_end 的数据框
    :param track_path_list: track 文件路径列表（.h5 或 .bw）
    :param keep_target_center_fraction: 中心目标区间比例，需与训练时一致
    :return: 过滤后的数据框
    """
    import h5py
    import pyBigWig

    handles = []
    try:
        for path in track_path_list:
            if path.endswith(".h5"):
                handles.append(h5py.File(path, "r"))
            elif path.endswith(".bw"):
                handles.append(pyBigWig.open(path))
            else:
                raise ValueError(f"Unsupported track file format: {path}. Expected '.h5' or '.bw'.")

        keep = np.zeros(len(regions), dtype=bool)
        rows = regions[["chrom", "region_start", "region_end"]].itertuples(index=False, name=None)
        for i, (chrom, region_start, region_end) in enumerate(tqdm.tqdm(rows, total=len(regions))):
            offset = int((region_end - region_start) * (1 - keep_target_center_fraction) // 2)
            start = int(region_start) - 1 + offset
            end = int(region_end) - 1 - offset
            for path, handle in zip(track_path_list, handles):
                if path.endswith(".h5"):
                    window = np.asarray(handle[chrom][start:end])
                else:
                    window = handle.values(chrom, start, end, numpy=True)
                if np.nan_to_num(window, nan=0.0).any():
                    keep[i] = True
                    break
    finally:
        for handle in handles:
            handle.close()

    print(f"drop all-zero signal regions: {int((~keep).sum())} / {len(regions)}")
    return regions[keep]

def load_Data(
    gene_df,
    faidx,
    TSS_region_len_up,
    TSS_region_len_down,
    strand_mode=False,
    track_path_list=None,
    keep_target_center_fraction=1.0,
):
    """
    加载基因数据框，计算 TSS 上下游区域坐标并去重
    :param gene_df: 基因数据框
    :param faidx: pyfaidx
    :param TSS_region_len_up: TSS区域长度 up
    :param TSS_region_len_down: TSS区域长度 down
    :param strand_mode: False 时直接使用 gene_filter（以 start 作为 TSS）；
                        True 时正链用 start，负链用 end
    :param track_path_list: 传入 track 文件路径（.h5/.bw）时预扫描信号，
                            丢弃中心目标区间全为 0 的区域；None 表示不过滤
    :param keep_target_center_fraction: 预扫描检查的中心区间比例，需与训练时一致
    :return: 含 region_start / region_end 的基因数据框
    """
    filted_gene_df = gene_filter(
        gene_df, faidx, TSS_region_len_up, TSS_region_len_down, strand_mode=strand_mode
    ).copy()
    filted_gene_df["region_start"], filted_gene_df["region_end"] = _tss_regions(
        filted_gene_df, TSS_region_len_up, TSS_region_len_down, strand_mode
    )

    print("before drop duplicates: ", filted_gene_df.shape)
    filted_gene_df = filted_gene_df.drop_duplicates(subset=["chrom", "region_start", "region_end"])
    print("after drop duplicates: ", filted_gene_df.shape)

    if track_path_list is not None:
        filted_gene_df = _drop_zero_signal_regions(
            filted_gene_df, track_path_list, keep_target_center_fraction
        )

    return filted_gene_df

def crop_center(x: Optional[Union[torch.Tensor,np.ndarray]], keep_target_center_fraction: float = 0.375):
    """Crop the central sequence-length fraction for arrays of size (..., seq_len, num_tracks)"""
    if x is None:
        raise ValueError("Input array cannot be None.")
    seq_len = x.shape[-2]
    target_offset = int(seq_len * (1 - keep_target_center_fraction) // 2)
    target_length = seq_len - 2 * target_offset
    return x[..., target_offset:target_offset + target_length, :]

def create_targets_scaling_fn(
    metadata_df: pd.DataFrame
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Build a scaling function that uses the track means to normalise and softclip the targets.
    """
    # Open bigwig files and compute track statistics
    track_means = metadata_df["mean"].to_numpy()
    print(f"Track means: {track_means}")
    print(f"Number of tracks: {track_means.shape}")

    # Create tensor from computed means
    track_means_tensor = torch.tensor(track_means, dtype=torch.float32)

    def transform_fn(x: torch.Tensor) -> torch.Tensor:
        # Move constants to correct device then normalize
        means = track_means_tensor.to(x.device)
        scaled = x / means

        # Smooth clipping: if > 10, apply formula
        clipped = torch.where(
            scaled > 10.0,
            2.0 * torch.sqrt(scaled * 10.0) - 10.0,
            scaled,
        )
        return clipped

    return transform_fn

def transform_fn(x: torch.Tensor, track_label_list: Optional[List[int]] = None) -> torch.Tensor:
    """
    对 RNA-Seq tracks 进行3/4幂次变换, 若幂次大于384则使用384+(y-384)^(1/2)。
    对 ATAC-Seq tracks 使用 arcsinh 标准化。
    :param x: 输入的track值，shape (..., num_tracks)
    :param track_label_list: track 类型标签，0 为 RNA-Seq，1 为 ATAC-Seq
    :return: 变换后的值
    """
    if track_label_list is None:
        transformed = torch.pow(x, 0.75)
        # mask = transformed > 384 # 仅进行0.75变换，数据深度不足
        # transformed[mask] = 384 + torch.sqrt(transformed[mask] - 384)
        return transformed

    labels = torch.tensor(track_label_list, dtype=torch.long, device=x.device)
    if labels.numel() != x.shape[-1]:
        raise ValueError(
            f"track_label_list length ({labels.numel()}) must match number of tracks ({x.shape[-1]})."
        )

    transformed = torch.empty_like(x)
    rna_mask = labels == 0
    atac_mask = labels == 1
    if (~(rna_mask | atac_mask)).any():
        invalid_labels = labels[~(rna_mask | atac_mask)].unique().tolist()
        raise ValueError(f"Unsupported track labels: {invalid_labels}. Expected 0 (RNA-Seq) or 1 (ATAC-Seq).")

    if rna_mask.any():
        rna_transformed = torch.pow(x[..., rna_mask], 0.75)
        # clip_mask = rna_transformed > 384 # 仅进行0.75变换，数据深度不足
        # rna_transformed[clip_mask] = 384 + torch.sqrt(rna_transformed[clip_mask] - 384)
        transformed[..., rna_mask] = rna_transformed

    if atac_mask.any():
        transformed[..., atac_mask] = torch.asinh(x[..., atac_mask])

    return transformed

# def transform_fn(x: torch.Tensor) -> torch.Tensor:
#     """
#     Transform the input tensor by normalizing and clipping.
#     """
#     # Move constants to correct device then normalize
# 
#     means = x.mean(dim=-1, keepdim=True)
# 
#     eps = 1e-8
#     means = torch.clamp(means, min=eps)
#     
#     scaled = x / means
# 
#     # Smooth clipping: if > 10, apply formula
#     clipped = torch.where(
#         scaled > 10.0,
#         2.0 * torch.sqrt(scaled * 10.0) - 10.0,
#         scaled,
#     )
#     return clipped

def load_ckpt_with_compile(
    my_models: nn.Module, 
    ckpt_path: str, 
    device: str = "cuda", 
    prefix_in_lightning: str = "mymodel.",
    compile: bool = False,
    strict: bool = True,
):
    """Load checkpoint.

    Args:
        my_models (pl.LightningModule): pl.LightningModule to load checkpoint.
        ckpt_path (str): Checkpoint path.
        device (str, optional): Device to load checkpoint. Defaults to "cuda".
        prefix_in_lightning (str, optional): Prefix in Lightning checkpoint. Defaults to "mymodel.".
        compile (bool, optional): Whether to compile model. Defaults to False.
        strict (bool, optional): Whether to strictly load state_dict (for RoPE cache, False). Defaults to True.

    Return:
        my_models: Loaded model for eval
    """
    checkpoint = torch.load(ckpt_path, map_location=device)  # 或 "cuda" if GPU

    # 2. 提取 state_dict（注意：Lightning 保存的 key 带有 "model." 前缀）
    state_dict = checkpoint["state_dict"]

    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith(prefix_in_lightning):
            new_k = k[len(prefix_in_lightning):]  # 去掉 "model." 前缀
            if compile:
                if "_orig_mod." in new_k: # 模型训练过程中使用torch.compile会在ckpt的权重文件中增加_orig_mod 需要去掉 否则无法加载
                    new_k = new_k.replace("_orig_mod.", "")

            # 跳过 RoPE 缓存（训练时缓存，推理时动态计算）
            if "rotary_embedding.cos_cached" in new_k or "rotary_embedding.sin_cached" in new_k:
                continue

            new_state_dict[new_k] = v
        else:
            # 可能还有其他非 model 的参数（如 loss_fn 等），跳过
            continue

    # 4. 加载到 my_models（纯 nn.Module）
    my_models.load_state_dict(new_state_dict, strict=strict)

    return my_models