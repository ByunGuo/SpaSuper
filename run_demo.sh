#!/bin/bash
set -e
#Visuim_h_b
#he2st_A1
#Xenium_human
prefix="/data/guobaiyun/pythonproject/prov-gigapath/Dataset/her2st_D1/"

# # download demo data
# ./download_demo.sh $prefix
# # download reference data
# ./download_references.sh
# # download pretrained models
# ./download_checkpoints.sh
# run pipeline
# ./run.sh $prefix
./run.sh $prefix
