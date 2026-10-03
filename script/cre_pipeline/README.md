# CRE Inference Pipeline

This folder contains a standalone implementation of the CRE analysis pipeline. It does not modify the existing inference examples in `script/`.

## Scripts

1. `01_model_validation.py`: validate model predictions on gene/BED regions; compute per-region Pearson, per-group summaries, optional track plots.
2. `02_saliency_map.py`: compute gradient-based saliency maps (supports both standard and MoE checkpoints).
3. `03_ism_scan.py`: run N-mask ISM on gene regions (sliding or fixed mask windows).
4. `04_cre_screening.py`: convert ISM importance scores into CRE candidate intervals.
5. `04_annotation.py`: assign target genes, merge optional motif/conservation/expression annotations, and rank CREs.
6. `05_validation_selection.py`: select validation candidates and generate an experiment design document.

Shared helpers live in `common.py`. Model loading in `common.py` supports both standard heads and MoE (`use_moe = true` in the TOML config).

## Sample Order File

All pipeline steps are driven by a single `--sample-order` file: a **flat mapping of group name → track indices** (JSON or TOML). This is the single source of truth for grouping, per-group metrics, ISM per-group scores, saliency score groups, and plot channel names/order.

There is **no RNA/ATAC distinction and no auto-inference** anywhere in the pipeline: only the groups you define in this file are computed and plotted. Track indices are positions in `config['bigwig_files']` (i.e. the model output's last dimension).

Example (`config/sample_order.toml`):

```toml
C3 = [0, 1, 2]
C6 = [3, 4, 5]
# ... C12 / C24 / C36 / C48
T3 = [18, 19, 20]
T6 = [21, 22, 23]
# ... T12 / T24 / T36 / T48
flower = [36, 37, 38]
# ... fruit / leaf / root / stem / tuber
```

Optional `[delta]` table defines **explicit** contrast pairs (no automatic pairing):

```toml
[delta]
"3" = ["T3", "C3"]     # delta name = [lhs group, rhs group]
"12" = ["T12", "C12"]
```

Rules:

- Group names and delta names are arbitrary strings; `delta` is a reserved key.
- Group order in the file is preserved and becomes the plot channel order.
- Validation: groups must be non-empty; indices must be within `[0, num_tracks)`; delta pairs must reference existing groups.
- Delta rows (`region_delta_metrics.csv`, `ism_window_delta.csv`) are produced only for pairs defined in `[delta]`.

## Step 1: Model Validation (`01_model_validation.py`)

This script evaluates prediction quality at **region level** first, then summarizes group performance across regions. It does **not** pool all batches/regions into a single global Pearson.

### Metrics

For each gene region:

- **`pearson_global`**: mean Pearson across all tracks (sequence-level correlation per track).
- **Per-track Pearson**: one value per track index.
- **Per-group Pearson / Spearman / peak AUC**: groups come from `--sample-order` (e.g. `C3`, `T12`); tracks within a group are averaged before correlation.
- **Delta metrics per region**: only for pairs defined in the `[delta]` table (e.g. `"3": ["T3", "C3"]`).

Across all regions, `global_metrics.json` reports **`group_summary`** and **`delta_summary`** (mean / median / std over regions) for each group / delta pair.

### Outputs

Written to `--output-dir` (default `results/model_performance`):

| File | Description |
|------|-------------|
| `region_prediction_summary.csv` | One row per region: coordinates, `mean_pred`, `mean_target`, `pearson_global` |
| `region_pearson_per_track.csv` | Per-region, per-track Pearson |
| `region_pearson_per_group.csv` | Per-region, per-group Pearson / Spearman / peak AUC (`group_key` = sample-order group name) |
| `region_delta_metrics.csv` | Per-region delta Pearson / Spearman (only `[delta]` pairs) |
| `track_summary.csv` | Per-track Pearson summarized across regions |
| `global_metrics.json` | `sample_order`, `delta_pairs`, `group_summary`, `delta_summary`, `track_summary` |
| `plots/{chrom}/{region_id}.png` | Optional track plots (only with `--plot`) |

Plots use `visualization_channels_means` with the sample-order groups (tracks within a group averaged).

### Useful CLI flags

Shared model/data flags come from `common.py`: `--config`, `--ckpt`, `--sample-order`, `--batch-size`, `--limit-regions`, etc.

Step-1 specific flags:

- `--regions-bed`: optional BED instead of config `gene_bed`
- `--output-dir`: result directory
- `--peak-target-percentile`: threshold for per-region peak AUC (default `90.0`)
- `--plot`: save per-region track plots
- `--plot-limit-regions`: upper Y-axis limit for plots (lower bound fixed at `0`)
- `--plot-workers`: multiprocessing workers for plotting (default `8`)

Example:

```bash
python script/cre_pipeline/01_model_validation.py \
  --config fineturn_my.toml \
  --ckpt "$CKPT" \
  --sample-order config/sample_order.toml \
  --limit-regions 2 \
  --batch-size 1 \
  --plot \
  --plot-limit-regions 10 \
  --output-dir results/model_performance_smoke
```

## Step 2: Saliency Map (`02_saliency_map.py`)

Computes gradient saliency maps for selected regions with the same model-loading path used by the pipeline (`common.load_model_for_inference`), so `use_moe = true` checkpoints are supported automatically.

### Inputs

- Regions: `--regions-bed` or default config gene regions
- Scoring tracks:
  - `--track-indices 0,1,2` (explicit list), or
  - `--score-group T12` (a group name resolved from `--sample-order`), or
  - neither: all tracks are scored together
- Optional logits sub-window: `--saliency-region start:end`

`--sample-order` is only required when `--score-group` is used.

### Outputs

Written to `--output-dir` (default `results/saliency`):

| File | Description |
|------|-------------|
| `gradients_ordered_<chunk>.npy` | Concatenated saliency gradients for each chunk |
| `embeddings_ordered_<chunk>.npy` | Concatenated one-hot inputs for each chunk (`--save-onehot`) |
| `saliency_chunk_<chunk>.csv` | Region-to-row mapping for each saved chunk |
| `saliency_run_config.json` | Run configuration and selected tracks/groups |

### Example

```bash
python script/cre_pipeline/02_saliency_map.py \
  --config fineturn_my.toml \
  --ckpt "$CKPT" \
  --sample-order config/sample_order.toml \
  --score-group T24 \
  --limit-regions 100 \
  --chunk-size 200 \
  --output-dir results/saliency \
  --overwrite
```

## Step 3: ISM Scan (`03_ism_scan.py`)

This script runs **N-mask in silico mutagenesis** on gene regions defined the same way as step 1 (`gene_bed` + `TSS_up` / `TSS_down`, typically 51.2 kb). Each mask window is inferred separately; importance is `original_score - masked_score`.

### Mask schemes

Choose one scheme per run with `--ism-scheme`:

| Scheme | Description |
|--------|-------------|
| `sliding` | Slide a fixed-length window with step `s`, replace window with `N` |
| `fixed` | Use predefined intervals from `--mask-intervals-json` |

Fixed-interval JSON format (keys must match the **`id` column** in `gene_bed`):

```json
{
  "geneA": [[1000, 1200], [5000, 5200]],
  "geneB": [[0, 200]]
}
```

Intervals are **0-based half-open genomic absolute coordinates**; the script converts them to region-relative offsets internally.

Example: `window_size=200`, `window_step=100`, `scan_start=0`, `scan_end=51200` → **511 windows** per region (+ 1 original inference).

### ISM scores

For each mask window the script writes scalar scores:

- **Overall track**: mean over all tracks (sequence mean, then track mean)
- **Per-track**: one importance value per track index
- **Per-group**: one importance per `--sample-order` group (e.g. `T12`)
- **Delta**: contrasts from the `[delta]` table, computed from masked vs original group scores

### Outputs

Written to `--output-dir` (default `results/ism`):

| File | Description |
|------|-------------|
| `ism_window_overall.csv` | One row per region × mask window, overall score/importance |
| `ism_window_per_track.csv` | Long format: region, window, track_idx, importance |
| `ism_window_per_group.csv` | Long format: region, window, group_key (sample-order name), importance |
| `ism_window_delta.csv` | Long format: region, window, delta_key, importance_delta (only `[delta]` pairs) |
| `region_metadata.csv` | One row per scanned region |
| `ism_parameters.json` | Run parameters and sample order |

**Note:** step 3 writes CSV window scores. `04_cre_screening.py` still expects the old `.npy` format (`delta_importance.npy` / `delta_importance_per_timepoint.npz`) and will need to be updated before running the full pipeline end-to-end.

### Useful CLI flags

- `--ism-scheme sliding|fixed`
- `--scan-TSS-up`, `--scan-TSS-down` (sliding, relative to the region TSS)
- `--window-size`, `--window-step` (sliding)
- `--mask-intervals-json` (fixed)
- `--inference-batch-size` (default `16`)
- `--max-windows` (smoke-test limit per region)
- `--limit-regions`, `--sample-order`, `--overwrite`

Sliding example:

```bash
python script/cre_pipeline/03_ism_scan.py \
  --config fineturn_my.toml \
  --ckpt "$CKPT" \
  --sample-order config/sample_order.toml \
  --ism-scheme sliding \
  --scan-TSS-up 3000 --scan-TSS-down 500 \
  --window-size 200 --window-step 100 \
  --limit-regions 1 \
  --max-windows 4 \
  --inference-batch-size 2 \
  --output-dir results/ism_smoke \
  --overwrite
```

## Example Run

Set the checkpoint once:

```bash
CKPT=/path/to/model.ckpt
SAMPLE_ORDER=config/sample_order.toml
```

Run a small smoke test first:

```bash
python script/cre_pipeline/01_model_validation.py \
  --ckpt "$CKPT" --sample-order "$SAMPLE_ORDER" \
  --limit-regions 2 --batch-size 1 \
  --output-dir results/model_performance_smoke
python script/cre_pipeline/03_ism_scan.py \
  --ckpt "$CKPT" --sample-order "$SAMPLE_ORDER" \
  --ism-scheme sliding --limit-regions 1 --max-windows 4 \
  --window-size 200 --window-step 100 \
  --inference-batch-size 2 \
  --output-dir results/ism_smoke \
  --overwrite
python script/cre_pipeline/04_cre_screening.py --ism-dir results/ism_smoke --output-dir results/cre_candidates_smoke --min-width 1 --max-width 500
python script/cre_pipeline/04_annotation.py --cre-file results/cre_candidates_smoke/infection_specific_cre.csv --output-dir results/annotation_smoke --final-dir results/final_smoke
python script/cre_pipeline/05_validation_selection.py --ranked-file results/final_smoke/cre_ranked.csv --output-dir results/validation_smoke
```

## Optional Annotation Inputs

`04_annotation.py` can run with only CRE coordinates. Additional evidence can be merged when available:

- `--gene-annotation genes.gff3`: nearest gene assignment.
- `--motif-positions motif_hits.bed`: motif overlaps per CRE and motif summary.
- `--conservation-table cre_conservation.csv`: columns such as `cre_id`, `mean_phylop`, `mean_phastcons`, `conservation_rank`.
- `--expression-table gene_foldchange.csv`: columns `target_gene` or `gene_id`, plus `gene_foldchange`.

Missing optional inputs are kept as `unknown` or zero-valued ranking features so the core pipeline still completes.
