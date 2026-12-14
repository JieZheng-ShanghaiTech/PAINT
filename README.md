# PAINT

Predicting single-cell perturbation responses on a pathway-anchored canvas.

PAINT renders a cell's expression vector as a 2-D image whose layout is dictated by
the Reactome hierarchy, compresses it with a pathway-structured vision transformer
into a 194-token pathway state, and predicts a perturbation's effect by moving that
state. The perturbation is encoded **only** from the canvas coordinates of its target
genes — no ESM, GenePT, or GNN prior — which is what allows a gene never seen in
training to be a valid test perturbation.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="The PAINT framework">
</p>

By default the pathway encoder, footprint, transport, and decoder (~109M + ~40M
parameters) are trained end-to-end from random initialization; pass `--pretrained-encoder`
to load and freeze a pretrained encoder checkpoint instead.

## Pathway Canvas

<p align="center">
  <img src="assets/pathway_canvas.png" width="96%" alt="The pathway canvas: tiling, single-cell input, and perturbation response">
</p>

The `448 × 352` canvas (`32 × 32 = 1,024` patches of `14 × 11` pixels) allocates patches across Reactome root categories in proportion to gene count, with a dedicated grey region for unannotated protein-coding genes (`(a)`). Because each gene is written once into every pathway block it belongs to (`1` to `456` patches), the same 2-D geometry renders both a single cell's `log1p-CPM` expression (`(b)`) and a perturbation's transcriptional shift `Δ` (`(c)`), while giving unseen target genes an immediate parameter-free spatial footprint.

## Install

```bash
git clone https://github.com/JieZheng-ShanghaiTech/PAINT.git && cd PAINT
pip install -e .
# optional for raw h5ad preprocessing (paint.prepare perturbation):
# pip install -e ".[prep]"
```

## Data

Set `PAINT_ROOT` to a directory with the prepared canvas assets and screens:

```bash
export PAINT_ROOT=/path/to/paint-data
```

```
$PAINT_ROOT/
├── external/masks/           phase2_mask.pt, phase3_mask.pt,
│                             root_to_patch_mask.pt, subtoken_to_patch_mask.pt
├── external/indices/         gene_to_pixels.pt, gene_copy_count.pt, metadata.pt
├── preprocessed/<Dataset>/   obs.parquet, var.parquet, data.npy, indices.npy, indptr.npy
├── checkpoints/encoder.pt    optional pretrained pathway encoder (only for --pretrained-encoder)
├── references/               <dataset>_test_reference.pt
└── deg_stats/                <dataset>_deg_stats.pkl   (optional)
```

Nothing else in the codebase carries a path; `paint/config.py` resolves them all.

## Use

```bash
# train OOD or seen-perturbation cell-holdout end-to-end from random initialization (selects best.pt on validation)
python -m paint.train --dataset norman --setting ood --out runs/norman_s42 --seed 42

# optional: use a frozen pretrained encoder ($PAINT_ROOT/checkpoints/encoder.pt) instead
# python -m paint.train --dataset norman --setting ood --pretrained-encoder --out runs/norman_pre_s42 --seed 42

# score once on test against the hash-pinned reference (pass --seed 42/43/44 to paint.train for 3-seed runs)
python -m paint.eval --dataset norman --ckpt runs/norman_s42/best.pt
```

Datasets: `norman`, `adamson`, `replogle_k562ess`, `replogle_rpe1`. One fixed
configuration is shared across all of them — there is no per-dataset tuning.

## Layout

| module | |
|---|---|
| `config.py` | paths, dataset registry/presets, canvas geometry, `TrainConfig` & `LossConfig` |
| `prepare.py` | canvas layout/masks/indices (`paint.prepare canvas`), h5ad→CSR prep & condition dataset |
| `model.py` | canvas render, ViT+Perceiver encoder, footprint, transport, decoder & population loss |
| `train.py` | end-to-end training loop from random init (or `--pretrained-encoder` frozen mode) |
| `eval.py` | population and per-cell distribution scoring against strict test references |
| `utils.py` | logging, seeding, bottleneck banks, population/distribution metrics & payload hashing |

`paint/` contains only the six core modules above. Optional component ablations and
interpretability probes live in `extras/`.

This is a PAINT-only release: the linear/deep **baselines** (ridge, global-mean, and
the external methods) and the experiment-orchestration shell scripts are not
included. PAINT's predictions are scored against the same strict, hash-pinned
reference those methods use, so numbers produced here line up with the reported
comparison without shipping the baseline code.

## Loss

The objective (a bare `LossConfig()`) is the adopted **w100 + fg_w1** loss, five terms:

- whole-genome Huber on Δ, with the top-300-by-|target| genes up-weighted ×100
  (`top300_weight=100`) — the "w100" soft up-weight that replaced the earlier hard
  top-300 mask and fixes the R²/magnitude calibration;
- a weighted Pearson term over the same up-weighted set;
- a **full-genome** direction hinge — the "fg_w1" term — which agrees in sign across
  all genes rather than only the DE set.

It was reached by ablating a 14-term loss down to the terms that carry signal;
`paint/model.py` (`population_loss`) implements this one recipe directly.

## Evaluation

Because a perturbation moves a few hundred of ~20,000 genes, whole-transcriptome
error is dominated by the unchanged majority that a constant already predicts.
Metrics are therefore reported on the genes that move, using the **same names and
definitions as the paper** (`paint/utils.py`). For a prediction Δ̂ and observed
change Δ, over a gene subset (top-`k` by |Δ|, or the condition's significance-selected
DEG set):

| metric | definition |
|---|---|
| `pcc{k}`, `pcc_all`, `pcc_deg` | Pearson correlation of (Δ̂, Δ) over the top-`k`, all genes, or the DEG set |
| `dir{k}`, `dir_deg` | fraction of genes whose predicted sign matches the observed sign |
| `resid{k}`, `resid_deg` | Pearson of the **perturbation-specific residual** r = Δ − Δ̄, where Δ̄ is the gene-wise mean response across **training perturbations** (Eq. 2), evaluated over conditions with finite variance (`|S| >= 3`) |
| `ovl{k}`, `ovl_deg` | **overlap** between the model's largest predicted changes and a reference set of the same size (top-`k`, or the DEG set) |
| `mae` | pseudobulk mean absolute error (monitoring) |

`paint.eval` reports `pcc20/50/300`, `pcc_all`, `pcc_deg`, `dir20/50/300`, `dir_deg`,
`resid300`, `resid_deg`, `ovl20/50`, `ovl_deg`. The headline unseen-perturbation
comparison is `pcc300` and `resid300`; validation selects `best.pt` on `pcc300 + ovl20`.

Predictions are scored against a strict, hash-pinned reference, so every method is
compared on identical ground truth and a mismatch is an error rather than a silent
re-alignment. `paint.eval` prints the `reference_hash` it scored against.

Checkpoints (`best.pt`) are selected on validation (`pcc300 + ovl20`) and evaluated
once against the held-out test reference; ablation utilities live in `extras/`.

## Citation

```bibtex
@inproceedings{feng2027paint,
  title     = {PAINT: Predicting Genetic Perturbation Responses on a Pathway-Anchored Canvas},
  author    = {Yimiao Feng and Ting Lu and Jie Zheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
