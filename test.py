import os
import timm
import torch

from PIL import Image
from torchvision import transforms
import os
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union
from pathlib import Path
from tqdm import tqdm
import tempfile
import numpy as np
import pandas as pd
import logging
import shutil

from gigapath.preprocessing.data.create_tiles_dataset import *

from os import makedirs
from os.path import join
from huggingface_hub import hf_hub_download
import json
from tifffile import imread
import huggingface_hub
from gigapath.pipeline import tile_one_slide
from gigapath.preprocessing.data.slide_utils import find_level_for_target_mpp
from gigapath.pipeline import load_tile_slide_encoder
from gigapath.pipeline import run_inference_with_tile_encoder
from gigapath.pipeline import run_inference_with_slide_encoder
# os.environ["HF_TOKEN"] = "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"
# assert "HF_TOKEN" in os.environ, "Please set the HF_TOKEN environment variable to your Hugging Face API token"

# # Download the pretrained weights
local_dir = "./checkpoints"
# makedirs(local_dir, exist_ok=True)

# hf_hub_download(
#     "prov-gigapath/prov-gigapath",
#     filename = "pytorch_model.bin",
#     local_dir = local_dir,
#     force_download = True
# )

# hf_hub_download(
#     "prov-gigapath/prov-gigapath",
#     filename = "slide_encoder.pth",
#     local_dir = local_dir,
#     force_download = True
# )

# hf_hub_download(
#     "prov-gigapath/prov-gigapath",
#     filename = "config.json",
#     local_dir = local_dir,
#     force_download = True
# )
config = json.load(open(join(local_dir, "config.json")))

## Test loading pretrained models locally
tile_encoder = timm.create_model(
    model_name=config['architecture'],
    checkpoint_path=join(local_dir, "pytorch_model.bin"),
    **config["model_args"]
)
#tile_encoder.eval()

#slide level(whole image)
# slide_encoder = create_slide_encoder(
#     pretrained = join(local_dir, "slide_encoder.pth"),
#     model_arch = "gigapath_slide_enc12l768d",
#     in_chans = 1536,
#     global_pool = True
# )
# slide_encoder.eval()


    


logging.getLogger().setLevel(logging.INFO)

# 如果想预测自己的图像可以更改下面的值
slide_path = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/PROV-000-000001.ndpi'#PROV-000-000001.ndpi/he-raw.tif
# 注：Prov-GigaPath 使用以 0.5 MPP 预处理的载玻片进行训练。确保为 0.5 MPP 使用适当的级别。
# 这里使用  1_slide_mpp_check.py  的方法检查图像
# 检查图像 mpp = 0.5 的层数
tmp_dir = './Dataset/Visium_human/outputs/preprocessing/' # 分割后的图像保存的路径
target_mpp = 0.5
level = 1#find_level_for_target_mpp(slide_path, target_mpp)
tile_size = 4096
if level is not None:
    print(f"mpp为0.5的层数是: {level}")
else:
    raise EOFError('没有找到mpp为0.5的层数')
 
tile_one_slide(slide_path, save_dir=tmp_dir, level=level, tile_size=tile_size)

 
# 加载图片
slide_dir = "./Dataset/Visium_human/outputs/preprocessing/output/" + os.path.basename(slide_path) + "/"
image_paths = [os.path.join(slide_dir, img) for img in os.listdir(slide_dir) if img.endswith('.png')]
 
print(f"找到 {len(image_paths)} 个图像")

# 模型加载
# tile_encoder, slide_encoder_model = load_tile_slide_encoder(global_pool=True)
 
# 运行平铺级别推理
tile_encoder_outputs = run_inference_with_tile_encoder(image_paths, tile_encoder)
embedding_dir = "./Dataset/Visium_human/outputs/preprocessing/output/" + os.path.basename(slide_path) + "/files"
np.save(f'{embedding_dir}/tile_embeds.npy', tile_encoder_outputs['tile_embeds'])
np.save(f'{embedding_dir}/tile_coords.npy', tile_encoder_outputs['coords'])
for k in tile_encoder_outputs.keys():
    print(f"tile_encoder_outputs[{k}].shape: {tile_encoder_outputs[k].shape}")
    
 
# # run inference with the slide encoder
# slide_embeds = run_inference_with_slide_encoder(slide_encoder_model=slide_encoder_model, **tile_encoder_outputs)
# print(slide_embeds.keys())
 
# for i in slide_embeds:
#     print(i)
#     print(slide_embeds[i].shape)
 

