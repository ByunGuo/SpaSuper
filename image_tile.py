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
import cv2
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

def load_image(img_path):
    img_type = Path(img_path).suffix
    if img_type == '.tif':
        img = imread(img_path)
    if img_type == '.jpg':
        img = cv2.imread(img_path)
    return img

def is_already_processed(output_tiles_dir):
    if not output_tiles_dir.exists():
        return False

    if len(list(output_tiles_dir.glob("*.png"))) == 0:
        return False

    dataset_csv_path = output_tiles_dir / "dataset.csv"
    try:
        df = pd.read_csv(dataset_csv_path)
    except:
        return False

    return len(df) > 0

def patchify1(x, patch_size, locs):#直接分割
    shape_ori = np.array(x.shape[:2])
    shape_ext = (
            (shape_ori + patch_size - 1)
            // patch_size * patch_size)
    x = np.pad(
            x,
            (
                (0, shape_ext[0] - x.shape[0]),
                (0, shape_ext[1] - x.shape[1]),
                (0, 0)),
            mode='edge')
    tiles_shape = np.array(x.shape[:2]) // patch_size
    # x = rearrange(
    #         x, '(h1 h) (w1 w) c -> h1 w1 h w c',
    #         h=patch_size, w=patch_size)
    # x = rearrange(
    #         x, '(h1 h) (w1 w) c -> (h1 w1) h w c',
    #         h=patch_size, w=patch_size)
    tiles = []
    tile_location = []
    for i0 in range(tiles_shape[0]):
        a0 = i0 * patch_size  # TODO: change to patch_size[0]
        b0 = a0 + patch_size  # TODO: change to patch_size[0]
        for i1 in range(tiles_shape[1]):
            a1 = i1 * patch_size  # TODO: change to patch_size[1]
            b1 = a1 + patch_size  # TODO: change to patch_size[1]
            tiles.append(x[a0:b0, a1:b1])
            tile_location.append([a0, a1])

    tiles_array = np.array(tiles)
    tiles_array = tiles_array.transpose((0,3,1,2))
    tile_location_array = np.array(tile_location)
    occupancies = np.zeros(len(tiles_array))
    return tiles_array, tile_location_array, occupancies

def patchify(img, tile_size, locs):#根据位置分割
    shape = np.array((tile_size, tile_size))
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    x_list = []
    tile_location = []
    for s in locs:
        x = img[
                s[0]+r[0][0]:s[0]+r[0][1],
                s[1]+r[1][0]:s[1]+r[1][1]]
        x_list.append(x)
        tile_location.append([s[0], s[1]])
    x_list = np.stack(x_list)
    x_list = x_list.transpose((0,3,1,2))
    location_array = np.array(tile_location)
    occupancies = np.zeros(len(x_list))
    return x_list, location_array, occupancies

def process_slide(sample: Dict["SlideKey", Any], margin: int, tile_size: int,
                  foreground_threshold: Optional[float], occupancy_threshold: float, output_dir: Path,
                  thumbnail_dir: Path,
                  tile_progress: bool = False) -> str:
    """Load and process a slide, saving tile images and information to a CSV file.

    :param sample: Slide information dictionary, returned by the input slide dataset.
    :param level: Magnification level at which to process the slide.
    :param margin: Margin around the foreground bounding box, in pixels at lowest resolution.
    :param tile_size: Lateral dimensions of each tile, in pixels.
    :param foreground_threshold: Luminance threshold (0 to 255) to determine tile occupancy.
    If `None` (default), an optimal threshold will be estimated automatically.
    :param occupancy_threshold: Threshold (between 0 and 1) to determine empty tiles to discard.
    :param output_dir: Root directory for the output dataset; outputs for a single slide will be
    saved inside `output_dir/slide_id/`.
    :param tile_progress: Whether to display a progress bar in the terminal.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    slide_metadata: Dict[str, Any] = sample["metadata"]
    keys_to_save = ("slide_id", "tile_id", "image", "label",
                    "tile_x", "tile_y")#, "occupancy"
    metadata_keys = tuple("slide_" + key for key in slide_metadata)
    csv_columns: Tuple[str, ...] = (*keys_to_save, *metadata_keys)
    print(csv_columns)
    slide_id: str = sample["slide_id"]
    rel_slide_dir = Path(slide_id)
    output_tiles_dir = output_dir / rel_slide_dir
    logging.info(f">>> Slide dir {output_tiles_dir}")
    if is_already_processed(output_tiles_dir):
        logging.info(f">>> Skipping {output_tiles_dir} - already processed")
        img = load_image(sample["image"])
        img_shape = img.shape[:2]
        return output_tiles_dir, img_shape

    else:
        output_tiles_dir.mkdir(parents=True, exist_ok=True)
        dataset_csv_path = output_tiles_dir / "dataset.csv"
        dataset_csv_file = dataset_csv_path.open('w')
        dataset_csv_file.write(','.join(csv_columns) + '\n')  # write CSV header

        n_failed_tiles = 0
        failed_tiles_csv_path = output_tiles_dir / "failed_tiles.csv"
        failed_tiles_file = failed_tiles_csv_path.open('w')
        failed_tiles_file.write('tile_id' + '\n')

        slide_image_path = Path(sample["image"])
        logging.info(f"Loading slide {slide_id} ...\nFile: {slide_image_path}")

        # Somehow it's very slow on Datarbicks
        # hack: copy the slide file to a temporary directory
        tmp_dir = tempfile.TemporaryDirectory()#创建临时目录
        tmp_slide_image_path = Path(tmp_dir.name) / slide_image_path.name
        logging.info(f">>> Copying {slide_image_path} to {tmp_slide_image_path}")
        shutil.copy(slide_image_path, tmp_slide_image_path)#copy to tmp_file
        sample["image"] = tmp_slide_image_path
        logging.info(f">>> Finished copying {slide_image_path} to {tmp_slide_image_path}")

        # image_tiles, rel_tile_locations, occupancies, _ = generate_tiles(sample["image"], tile_size,
        #                     sample["foreground_threshold"],
        #                     occupancy_threshold)
        img = load_image(sample["image"])
        img_shape = img.shape[:2]
    
        locs = pd.read_csv(sample["locs_path"], sep='\t')
        locs = np.stack([locs['y'], locs['x']], -1)
        
        image_tiles, tile_locations, occupancies = patchify(img, tile_size, locs#,
                            #sample["foreground_threshold"],
                            #occupancy_threshold
                            )
        print(image_tiles.shape, tile_locations.shape, image_tiles[0].shape)
        # origin in level-0 coordinate
        # location in the current level coordiante
        # tile_locations in level-0 coordinate
        # tile_locations = (sample["scale"] * rel_tile_locations
        #                     + sample["origin"]).astype(int)  # noqa: W503

        n_tiles = image_tiles.shape[0]
        logging.info(f"{n_tiles} tiles found")

        tile_info_list = []

        logging.info(f"Saving tiles for slide {slide_id} ...")
        for i in tqdm(range(n_tiles), f"Tiles ({slide_id[:6]}…)", unit="img", disable=not tile_progress):
            try:
                #print("------------------training---------------\n")
                tile_info = get_tile_info(sample, occupancies[i], tile_locations[i], rel_slide_dir)#
                tile_info_list.append(tile_info)

                save_image(image_tiles[i], output_dir / tile_info["image"])
                dataset_row = format_csv_row(tile_info, keys_to_save, metadata_keys)
                dataset_csv_file.write(dataset_row + '\n')
            except Exception as e:
                n_failed_tiles += 1
                descriptor = get_tile_descriptor(tile_locations[i])
                failed_tiles_file.write(descriptor + '\n')
                traceback.print_exc()
                warnings.warn(f"An error occurred while saving tile "
                                f"{get_tile_id(slide_id, tile_locations[i])}: {e}")

        dataset_csv_file.close()
        failed_tiles_file.close()

        # tile location overlay
        #visualize_tile_locations(sample, thumbnail_dir / (slide_image_path.name + "_roi_tiles.png"), tile_info_list, tile_size, origin_offset=sample["origin"])

        if n_failed_tiles > 0:
            # TODO what we want to do with slides that have some failed tiles?
            logging.warning(f"{slide_id} is incomplete. {n_failed_tiles} tiles failed.")

        logging.info(f"Finished processing slide {slide_id}")

        return output_tiles_dir, img_shape

def tile_tiff(slide_file, save_dir, tile_size, locs_path):#tile_size = 16
    # img = imread(slide_path)
    # tiles, shapes = patchify(img, patch_size=tile_size)

    slide_id = os.path.basename(slide_file)#返回path最后的文件名
    # slide_sample = {"image": slide_file, "slide_id": slide_id, "metadata": {'TP53': 1, 'Diagnosis': 'Lung Cancer'}}
    slide_sample = {"image": slide_file, "slide_id": slide_id, "metadata": {}, "locs_path": locs_path}

    save_dir = Path(save_dir)
    if save_dir.exists():
        print(f"Warning: Directory {save_dir} already exists. ")

    print(f"Processing slide {slide_file} with tile size {tile_size}. Saving to {save_dir}.")
    
    slide_dir, ori_shape = process_slide(
        slide_sample,
        margin=0,
        tile_size=tile_size,
        foreground_threshold=None,
        occupancy_threshold=0.1,
        output_dir=save_dir / "output",
        thumbnail_dir=save_dir / "thumbnails",
        tile_progress=True,
    )

    dataset_csv_path = slide_dir / "dataset.csv"
    dataset_df = pd.read_csv(dataset_csv_path)
    assert len(dataset_df) > 0
    failed_csv_path = slide_dir / "failed_tiles.csv"
    failed_df = pd.read_csv(failed_csv_path)
    assert len(failed_df) == 0

    print(f"Slide {slide_file} has been tiled. {len(dataset_df)} tiles saved to {slide_dir}.")

    return ori_shape

    


logging.getLogger().setLevel(logging.INFO)


slide_path = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/he.jpg'#PROV-000-000001.ndpi/he-raw.tif
locs_path = '/data/guobaiyun/pythonproject/prov-gigapath/Dataset/Visium_human/locs_200.tsv'#spot locs(int)

#spot/cell
tmp_dir = './Dataset/Visium_human/outputs/preprocessing/locs_200/'# 分割后的图像保存的路径

tile_size = 164#radius(16/70)
origin_shape = tile_tiff(slide_path, tmp_dir, tile_size, locs_path)

# 加载图片
slide_dir = tmp_dir + "output/" + os.path.basename(slide_path) + "/"
image_paths = [os.path.join(slide_dir, img) for img in os.listdir(slide_dir) if img.endswith('.png')]
print(image_paths)
print(f"找到 {len(image_paths)} 个图像")

# 模型加载
# tile_encoder, slide_encoder_model = load_tile_slide_encoder(global_pool=True)
# torch.cuda.empty_cache()

# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
# tile_encoder.half()
tile_encoder_outputs = run_inference_with_tile_encoder(image_paths, tile_encoder)
embedding_dir = tmp_dir + "output/" + "files" + os.path.basename(slide_path)
Path(embedding_dir).mkdir(parents=True, exist_ok=True)

#cell
# target_shape = origin_shape // tile_size
# tile_emb_re = tile_encoder_outputs['tile_embeds'].reshape(target_shape[0], target_shape[1], tile_encoder_outputs['tile_embeds'][-1])
# tile_locs_re = tile_encoder_outputs['coords'].reshape(target_shape[0], target_shape[1], tile_encoder_outputs['coords'][-1])
# np.save(f'{embedding_dir}/tile_embeds.npy', tile_emb_re)
# np.save(f'{embedding_dir}/tile_coords.npy', tile_locs_re)

#spot
np.save(f'{embedding_dir}/tile_embeds.npy', tile_encoder_outputs['tile_embeds'])
np.save(f'{embedding_dir}/tile_coords.npy', tile_encoder_outputs['coords'])

for k in tile_encoder_outputs.keys():
    print(f"tile_encoder_outputs[{k}].shape: {tile_encoder_outputs[k].shape}")

 
# tile_emb = np.load('./Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_embeds.npy')
# tile_locs = np.load('./Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_coords.npy')
# print(tile_emb.shape, tile_locs.shape)
# tiles_shape = (1488, 1344)
# print(tiles_shape)
# tile_emb_reshape = tile_emb.reshape(tiles_shape[0], tiles_shape[1], tile_emb.shape[-1])
# tile_locs_reshape = tile_locs.reshape(tiles_shape[0], tiles_shape[1], tile_locs.shape[-1])
# print(tile_emb_reshape.shape, tile_locs_reshape.shape)
# np.save(f'./Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_embeds_re.npy', tile_emb_reshape)
# np.save(f'./Dataset/Visium_human/outputs/preprocessing/highres/output/fileshe.jpg/tile_coords_re.npy', tile_locs_reshape)
