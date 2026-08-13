# SpaSuper

SpaSuper reconstructs cell-scale spatial gene expression by combining spot-level
expression, histology features, ordered local spatial context, and gene-gene
co-expression information.

## Environment

Create the environment and place the two HIPT weights in `checkpoints/`:

```bash
conda env create -f environment.yml
conda activate gigapath
```

Required checkpoints:

```text
checkpoints/vit256_small_dino.pth
checkpoints/vit4k_xs_dino.pth
```

The weights are available from the HIPT project.

## Dataset Input

`run.sh` expects one dataset directory containing:

```text
he-raw.tif or he-raw.jpg
cnts.tsv
locs-raw.tsv
pixel-size-raw.txt
radius-raw.txt
```

`cnts.tsv` contains spots as rows and genes as columns. The first column is the
spot identifier. `locs-raw.tsv` contains the corresponding spot coordinates.

Raw Xenium and Visium HD data can be converted with
`data_processing/preprocess_dataset.py`. Run the script with `--help` for the
platform-specific inputs.

## Complete Pipeline

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh data_demo/HER2ST_A1/
```

The command runs the complete reconstruction workflow:

1. Rescale and preprocess the histology image.
2. Extract HIPT histology features and determine the tissue mask.
3. Select highly variable genes and rescale spot coordinates.
4. Construct the gene-gene Pearson correlation matrix.
5. Train the cell-scale cross-modal alignment module. This stage uses fixed
   transcriptomic targets, matched-spot contrastive learning, and a weak
   cell-consistency constraint.
6. Load and freeze the aligned local spatial encoder, then train the SpaSuper
   reconstruction model with the expression-informed two-layer PCC-GCN and
   cell-gene bilinear fusion.
7. Predict and visualize cell-scale gene expression.

Alignment artifacts are written to:

```text
outputs/crossmodal_alignment.pth
outputs/alignment_metadata.json
outputs/crossmodal_target_state.npz
outputs/alignment_history.tsv
```

Reconstructed maps are written to:

```text
outputs/cnts_super_HIPT/<gene>.pickle
outputs/cnts_super_plot/<gene>.png
```

## Evaluation

Evaluation requires a matched high-resolution reference and is therefore kept
separate from `run.sh`. See the command-line help:

```bash
python scripts/evaluation.py --help
```

## Image Feature Checkpoints

SpaSuper uses the pretrained ViT models released with HIPT:

- `vit256_small_dino.pth`
- `vit4k_xs_dino.pth`

See <https://github.com/mahmoodlab/HIPT> for the original models and license.
