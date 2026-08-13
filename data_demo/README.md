# Demo Data

The example dataset is not included in the source-code archive because of its
size. Place each dataset in a separate subdirectory under `data_demo` using the
following layout:

```text
data_demo/DATASET_NAME/
|-- he-raw.jpg
|-- cnts.tsv
|-- locs-raw.tsv
|-- pixel-size-raw.txt
`-- radius-raw.txt
```

- `he-raw.jpg` may instead be provided as a TIFF image.
- `cnts.tsv` contains spot-by-gene expression values.
- `locs-raw.tsv` contains the corresponding spot coordinates.
- `pixel-size-raw.txt` contains the image resolution in micrometers per pixel.
- `radius-raw.txt` contains the spot radius in raw-image pixels.

Run the complete reconstruction workflow with:

```bash
bash run.sh data_demo/DATASET_NAME/
```

Visium HD and Xenium inputs can be prepared with
`data_processing/preprocess_dataset.py`.
