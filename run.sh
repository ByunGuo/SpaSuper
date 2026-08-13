#!/bin/bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}"

if [[ $# -ne 1 ]]; then
  echo "Usage: bash run.sh DATASET_DIR" >&2
  exit 1
fi
prefix="${1%/}/"
if [[ ! -d "${prefix}" ]]; then
  echo "Dataset prefix not found: ${prefix}" >&2
  exit 1
fi

device="cuda"  # "cuda" or "cpu"
pixel_size=0.5
n_genes=1000

# Preprocess the histology image.
echo "${pixel_size}" > "${prefix}pixel-size.txt"
python rescale.py "${prefix}" --image
python preprocess.py "${prefix}" --image

# Extract histology features and detect the tissue mask.
python extract_features.py "${prefix}" --device="${device}"
python get_mask.py \
  "${prefix}embeddings-hist.pickle" \
  "${prefix}mask-small.png"

# Select highly variable genes and prepare spatial coordinates.
python select_genes.py \
  --n-top="${n_genes}" \
  "${prefix}cnts.tsv" \
  "${prefix}gene-names.txt"
python rescale.py "${prefix}" --locs --radius

# Construct the gene correlation matrix.
python compute_pcc.py "${prefix}"

# Align local histology representations with fixed transcriptomic targets.
python crossmodal_alignment.py "${prefix}"

# Freeze the aligned spatial encoder, train SpaSuper, and reconstruct expression.
python impute.py "${prefix}" \
  --device "${device}"

# Visualize spot-level and reconstructed gene expression.
python plot_spots.py "${prefix}"
python plot_imputed_utils.py "${prefix}"
