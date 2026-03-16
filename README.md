# SRST

## A multimodal and cross-scale deep learning framework for the super-resolution reconstruction of spatial transcriptomics

## Overview
<p align="center"> <img src="images/model_pipeline.png" width="90%"> <br> <b>Figure:</b> Overview of the SpaSuper model architecture. </p>

SpaSuper is a multimodal and cross-scale deep learning framework designed for the super-resolution reconstruction of spatial transcriptomics (ST) data. The framework integrates gene expression profiles, histological image features, and spatial information to reconstruct high-resolution spatial gene expression maps from lower-resolution spatial transcriptomics measurements.

The model supports multiple spatial transcriptomics platforms, including Visium, VisiumHD, Xenium, and Spatial Transcriptomics, and provides preprocessing utilities for coordinate alignment and data transformation.

## Installation

We recommend running SpaSuper on a machine equipped with NVIDIA GPUs (e.g., TITAN RTX) with CUDA enabled.

1. Clone the repository
```
git clone https://github.com/ByunGuo/SpaSuper
cd prov-gigapath
```

2. Create the conda environment

```Shell
conda env create -f environment.yml
conda activate SpaSuper
```

## Data processing
Before running the model, the raw spatial transcriptomics data should be preprocessed.

For high-resolution datasets, the following scripts are provided to generate the required input files.
### VisiumHD Data
```Shell
VisiumHD_process.py
```
For VisiumHD, the coordinates are already in pixel space and do not require coordinate transformation.
Required inputs:
- VisiumHD spatial transcriptomics data

### Xenium Data
```Shell
xenium_process.py
```
For Xenium, the coordinates are provided in µm relative to the morphology image. They must be:
1. Converted from µm to pixel coordinates
2. Aligned with the histology image

Required inputs:
- Xenium spatial transcriptomics data
- Corresponding H&E histology image
- Image alignment matrix

## Data format
Below is the expected input data structure. We provide HER2ST-A1 as a demo dataset.

### Required files:
```
data_demo/HER2ST-A1/
├── he-raw.tif             # Raw histology image (TIFF or JPG)
├── cnts.tsv               # Gene expression count matrix
├── locs-raw.tsv           # Spot coordinates
├── pixel-size-raw.txt     # Pixel size in micrometers
└── radius-raw.txt         # Spot radius in pixels
```
### File descriptions
- he-raw.tif — Raw histology image (TIFF or JPG)
- cnts.tsv — Gene expression count matrix
- locs-raw.tsv — Spot spatial coordinates
- pixel-size-raw.txt — Pixel side length (micrometers)
    - For Visium data:
        ```
        pixel_size_raw ≈ 8000 / 2000 * tissue_hires_scalef
        ```
        where ```tissue_hires_scalef``` is stored in ```scalefactors_json.json```.
    
    - For full-resolution images: obtain from DPI metadata.

- radius-raw.txt — Spot radius (pixels)
    - For Visium data:
        ```
        spot_radius ≈ spot_diameter_fullres * 0.5 ≈ 55 * 0.5 / pixel_size_raw
        ```
    - If unknown, use the utility function in:
        ```
        processing_utils/utils.py
        ```

## Model Checkpoints
SpaSuper utilizes pretrained ViT-based checkpoints for image feature extraction. The following checkpoints are provided:
| Checkpoint              | Description                                                                                   | Download / Reference                                    |
| ----------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `vit256_small_dino.pth` | Small ViT (256 patch size) pretrained with DINO.  | [HIPT GitHub](https://github.com/mahmoodlab/HIPT/blob/master/HIPT_4K/Checkpoints/vit256_small_dino.pth) |
| `vit4k_xs_dino.pth`     | Extra-small ViT (4K patch size) pretrained with DINO. | [HIPT GitHub](https://github.com/mahmoodlab/HIPT/blob/master/HIPT_4K/Checkpoints/vit4k_xs_dino.pth) |


## Quick Start
```python
./run.sh
```
Requirements:
- Python 3.9 or higher
- GPU acceleration is strongly recommended

## Output and Downstream Analysis
After reconstruction, the pipeline generates:
```
outputs/cnts_super_HIPT/gene.pickle
outputs/cnts_super_plot/gene.png
he-rescaled.png
```
- This image is spatially aligned with the reconstructed gene expression maps
- Can be used for visualization of clustering or spatial patterns

Additional downstream analysis utilities are partly provided in:
```
processing_utils/utils.py
```

## Acknowledgements
The SpaSuper framework uses pretrained hierarchical Vision Transformer (ViT) models. The codebase and model weights build upon:
- [Vision Transformer](https://arxiv.org/abs/2010.11929)
- [DINO](https://github.com/facebookresearch/dino)
- [HIPT](https://github.com/mahmoodlab/HIPT)

We thank the authors for releasing the code and pretrained model weights.

## Contact
For questions, suggestions, or bug reports, please:
- Open an issue in this repository
- Or contact the author via email:
    ```
    g1431384383@gmail.com
    ```

