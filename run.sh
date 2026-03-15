#!/bin/bash
set -e

prefix="/data/guobaiyun/pythonproject/prov-gigapath/Dataset/HBCHD_test/"  # e.g. data/demo/|$1

device="cuda"  # "cuda" or "cpu"
pixel_size=0.5  # desired pixel size for the whole analysis
n_genes=1000  # number of most variable genes to impute

#preprocess histology image
echo $pixel_size > ${prefix}pixel-size.txt
python rescale.py ${prefix} --image #arg.img=true, arg.mask=false
python preprocess.py ${prefix} --image

# extract histology features
python extract_features.py ${prefix} --device=${device}

#detect tissue mask
#sys.argv[1]:${prefix}embeddings-hist.pickle; sys.argv[2]: ${prefix}mask-small.png
python get_mask.py ${prefix}embeddings-hist.pickle ${prefix}mask-small.png

# select most HVGs to predict
python select_genes.py --n-top=${n_genes} "${prefix}cnts.tsv" "${prefix}gene-names.txt"

# rescale coordinates and spot radius
python rescale.py ${prefix} --locs --radius
#compute pcc matrix across genes for cigc module
python compute_pcc.py ${prefix}

#pretrain transformer(align_embedding_HIPTreducedim_amp: if out of memory)
python crossmodal_alignment.py ${prefix}

# predict super-resolution gene expression
python impute.py ${prefix}

#he-rescaled.png
python plot_spots.py ${prefix}

#predition maps
python plot_imputed_utils.py ${prefix}


