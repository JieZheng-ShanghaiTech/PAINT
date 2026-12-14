# extras — ablations & interpretability (detachable)

Optional scripts reproducing component ablations and pathway probes using `paint`'s public API.
Removing `extras/` leaves the core `paint/` package unaffected.

```bash
export PAINT_ROOT=/path/to/paint-data
```

## Ablations (`ablations.py`)

Each arm varies one component while keeping the training recipe fixed (pass `--seed 42/43/44` for 3-seed runs, `--pretrained-encoder` to use a frozen pretrained encoder):

| arm | what it changes |
|---|---|
| `none` | unchanged PAINT control arm |
| `mean` | footprint: collapse per-copy coordinates to centroid |
| `shuffle` | canvas layout: permute pixel positions identically for encoder and footprint |
| `decoder` | decoder query table: `shared` / `frozen_rand` / `lowrank_hash` / `index_code` (`--decoder-mode`) |
| `nocond` | decoder: drop footprint FiLM modulation into per-gene queries |
| `genept` | footprint: add gated GenePT prior (`--genept-mode add`) or replace footprint (`replace`) |
| `loss` | objective (`--loss-variant`): `fullrange`, `top300w`, `deg`, `full_genome`, `no_rank`, `no_dir`, `no_rank_dir` |
| `transport` | transport network (`--transport-mode`): `identity`, `linear`, `mlp` |
| `membership` | footprint: Reactome pathway membership vector instead of canvas geometry |

```bash
# Train ablation arms
python extras/ablations.py --ablation loss       --loss-variant no_rank --dataset norman --seed 42 --out runs/abl_norank
python extras/ablations.py --ablation transport  --transport-mode mlp  --dataset norman --seed 42 --out runs/abl_mlp
python extras/ablations.py --ablation membership --dataset norman --seed 42 --out runs/abl_membership

# Evaluate any trained ablation arm on test against the frozen reference
python extras/ablations.py --ablation transport --transport-mode mlp --dataset norman --eval-ckpt runs/abl_mlp/best.pt --out runs/abl_mlp/test.json
python extras/ablations.py --ablation genept    --genept-mode add --genept-path GenePT.pkl --dataset norman --eval-ckpt runs/abl_genept/best.pt --out runs/abl_genept/test.json
```

## Interpretability & Analysis (`interp.py`)

```bash
# Linear 6-fold leave-conditions-out Ridge readout from Dz[t] -> true pathway dysregulation
python extras/interp.py --probe bottleneck --dataset norman --ckpt runs/norman_s42/best.pt --encoder-mode ckpt
python extras/interp.py --probe bottleneck --dataset norman --encoder-mode random --shuffle-canvas

# Gene canvas copy count vs. observed response strength
python extras/interp.py --probe redundancy --dataset norman

# Per-gene prediction error stratified by canvas copy count
python extras/interp.py --probe duplication --dataset norman --ckpt runs/norman_s42/best.pt --out runs/dup_norman.json

# Causal pathway-token replacement intervention on test
python extras/interp.py --probe intervention --dataset replogle_k562ess --ckpt runs/k562_s42/best.pt --out runs/interv_k562.json
```
