# SpaSuper

## Cross-modal integration for cell-scale reconstruction of spatial gene expression

SpaSuper is a multimodal and cross-scale deep learning framework for
super-resolution reconstruction of spatial transcriptomics (ST). It combines
spot-level gene expression, H&E histology, local spatial context, and
gene-gene co-expression to infer expression on a dense, near-cellular grid.

This repository contains the complete reconstruction workflow used in the
paper, from a formatted ST dataset to reconstructed gene-expression maps. Raw
Visium HD and Xenium data can also be converted to the required input format
with the included preprocessing utility.

## Model overview

<p align="center">
  <img src="images/model_pipeline.png" width="92%" alt="Overview of the SpaSuper framework">
</p>

SpaSuper consists of two coordinated stages:

1. **Cell-scale cross-modal alignment.** Multi-scale HIPT features and their
   ordered local neighborhoods are encoded by a spatial Transformer. Aggregated
   image representations are aligned with fixed transcriptomic targets using
   matched-spot contrastive learning and a weak cell-consistency constraint.
   The resulting spatial encoder is saved and frozen before reconstruction.
2. **Cross-scale reconstruction.** A two-layer GCN encodes genes using the
   Pearson gene-correlation graph and the observed spot-level expression
   profiles. Gene representations are fused with the aligned cell-scale image
   representations to reconstruct dense expression maps. Training is supervised
   by aggregating dense predictions back to the measured spots.

## Repository layout

```text
SpaSuper/
|-- run.sh                         # Complete reconstruction workflow
|-- crossmodal_alignment.py        # Stage 1: cross-modal alignment
|-- impute.py                      # Stage 2: training and reconstruction
|-- train.py                       # SpaSuper model and optimization
|-- extract_features.py            # HIPT histology feature extraction
|-- compute_pcc.py                 # Gene-correlation graph construction
|-- data_processing/
|   `-- preprocess_dataset.py      # Visium HD/Xenium preprocessing
|-- scripts/
|   `-- evaluation.py              # Evaluation against a matched reference
|-- checkpoints/                   # HIPT checkpoint location
|-- data_demo/                     # Example input location
`-- images/                        # Framework overview
```

## Installation

An NVIDIA GPU is strongly recommended for feature extraction and model
training. The supplied environment uses Python 3.9, PyTorch 2.0, and CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate gigapath
```

### Pretrained image encoders

SpaSuper uses the two pretrained Vision Transformer checkpoints released with
[HIPT](https://github.com/mahmoodlab/HIPT). Download the weights and place them
at the following paths:

```text
checkpoints/vit256_small_dino.pth
checkpoints/vit4k_xs_dino.pth
```

The model weights are intentionally not included in the source-code archive.

## Input data

Each dataset is stored in a separate directory with the following files:

```text
data_demo/HER2ST_A1/
|-- he-raw.jpg              # Raw H&E image; .tif is also supported
|-- cnts.tsv                # Spot-by-gene expression matrix
|-- locs-raw.tsv            # Spot coordinates in the raw H&E image
|-- pixel-size-raw.txt      # Micrometers per raw-image pixel
`-- radius-raw.txt          # Spot radius in raw-image pixels
```

`cnts.tsv` must contain spots as rows and genes as columns, with spot IDs in
the first column. `locs-raw.tsv` must contain the corresponding spot IDs and
spatial coordinates. Expression and coordinate rows must describe the same
spots and use the same ordering.

For Visium data, `pixel-size-raw.txt` can be derived from the full-resolution
image metadata and the Space Ranger scale factor. `radius-raw.txt` should give
half of the spot diameter in raw-image pixels.

The demonstration data are omitted from the compressed source release because
of file size. See `data_demo/README.md` for the same directory specification.

## Preparing Visium HD and Xenium data

`data_processing/preprocess_dataset.py` provides a common preprocessing path
for Visium HD and Xenium. Platform-specific functions load the original
expression matrix and image coordinates; quality control, highly variable gene
selection, and synthetic spot aggregation are then shared.

### Visium HD

The input directory should be a Space Ranger output containing
`binned_outputs/square_008um/` (or the bin size selected with `--bin-size`).

```bash
python data_processing/preprocess_dataset.py \
  --platform visium-hd \
  --input-dir PATH_TO_SPACE_RANGER_OUTPUT \
  --output-dir data_demo/VISIUM_HD \
  --n-genes 1000 \
  --bin-size 8
```

### Xenium

Xenium preprocessing reads `cell_feature_matrix.h5` and either
`cells.parquet` or `cells.csv.gz`. A 3 x 3 transformation matrix is required to
map morphology coordinates to the aligned H&E image.

```bash
python data_processing/preprocess_dataset.py \
  --platform xenium \
  --input-dir PATH_TO_XENIUM_OUTPUT \
  --output-dir data_demo/XENIUM \
  --alignment-matrix PATH_TO_ALIGNMENT_MATRIX.csv \
  --n-genes 1000
```

The preprocessing utility writes `cnts.tsv`, `locs-raw.tsv`,
`radius-raw.txt`, the selected high-resolution reference, and associated
metadata. Add the aligned H&E image and its pixel size to the output directory
before running SpaSuper. Use the command below for all available preprocessing
options:

```bash
python data_processing/preprocess_dataset.py --help
```

## Quick start

Run the complete workflow from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh data_demo/HER2ST_A1
```

To use a CPU, change `device="cuda"` to `device="cpu"` near the beginning of
`run.sh`. The default workflow selects 1,000 highly variable genes; change
`n_genes` in the same file when another panel size is required.

The script executes the following steps in order:

1. Rescale and preprocess the H&E image.
2. Extract hierarchical HIPT features and determine the tissue mask.
3. Select highly variable genes and rescale the spot coordinates.
4. Construct the gene-by-gene Pearson correlation matrix.
5. Train and save the cell-scale cross-modal alignment module.
6. Load and freeze the aligned spatial encoder.
7. Train SpaSuper and reconstruct dense gene-expression maps.
8. Plot the measured spot expression and reconstructed expression.

Intermediate files are written inside the dataset directory, so datasets can
be processed independently by passing a different directory to `run.sh`.

## Output

The principal outputs are stored under `<DATASET_DIR>/outputs/`:

```text
outputs/
|-- crossmodal_alignment.pth       # Frozen spatial encoder
|-- alignment_metadata.json        # Alignment configuration and gene order
|-- crossmodal_target_state.npz    # Fixed target transformation
|-- alignment_history.tsv          # Alignment training history
|-- training_loss_align.png
|-- training_loss.png
|-- cnts_completion_2D.tsv         # Completed spot-level expression
|-- cnts_super_HIPT/
|   `-- <gene>.pickle              # Dense reconstructed expression array
`-- cnts_super_plot/
    `-- <gene>.png                 # Reconstructed expression visualization
```

Measured spot-level expression plots are written to `<DATASET_DIR>/spots/`.
The alignment metadata records the exact gene order and model version; these
are validated when the frozen encoder is loaded for reconstruction.

## Evaluation

Evaluation is separate from `run.sh` because it requires a spatially matched
high-resolution reference. The included evaluator measures SpaSuper output
only and does not run competing methods.

```bash
python scripts/evaluation.py --help
```

For datasets without a matched high-resolution reference, the reconstruction
and visualization workflow can still be run, but reference-based quantitative
metrics are not available.

## Reproducibility notes

- Run all stages for one dataset with the same selected gene list. The
  reconstruction stage checks the gene names and ordering against the alignment
  metadata.
- Keep the generated `outputs/crossmodal_alignment.pth` together with its
  `alignment_metadata.json`; the alignment checkpoint is dataset-specific.
- The two HIPT checkpoints are used only as pretrained histology encoders. They
  are not replaced by the cross-modal alignment checkpoint.
- The complete pipeline has been verified end to end with the HER2ST_A1 example
  format using 346 spots and 1,000 selected genes.

## Acknowledgements

SpaSuper uses components and pretrained weights from the following projects:

- [Vision Transformer](https://arxiv.org/abs/2010.11929)
- [DINO](https://github.com/facebookresearch/dino)
- [HIPT](https://github.com/mahmoodlab/HIPT)

We thank the authors for making their implementations and pretrained models
available.

## Citation

If you use SpaSuper in your work, please cite:

> *Cross-modal integration of spatial transcriptomics and histological images
> for cell-scale reconstruction of spatial gene expression.*

The full citation will be added after publication.

## Contact

For questions or bug reports, open an issue in the code repository or contact
`g1431384383@gmail.com`.
