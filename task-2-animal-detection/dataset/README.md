# Dataset: Open Images V7 (animal subset)

The images are NOT included. `python training/prepare_dataset.py` downloads them.

- Official site: https://storage.googleapis.com/openimages/web/index.html
- Official download page: https://storage.googleapis.com/openimages/web/download_v7.html
- Download tool used: https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html

There is nothing to extract by hand. FiftyOne downloads into `%USERPROFILE%\fiftyone`,
and the script copies the needed images here.

## Format
`images/<split>/abc.jpg` pairs with `labels/<split>/abc.txt`.
Each line is `class_id x_center y_center width height`, with values from 0 to 1.
The class ID is the position in `config.yaml`, starting at 0.

## Splits
The official Open Images train, validation and test splits are kept separate
(up to 400 / 80 / 80 images per class, set in `config.yaml`).
Rare classes may have fewer.

## Check
    python training/prepare_dataset.py --verify

## Using your own images
Label them in YOLO format with the same class order, then put each image and its
.txt file in the matching split folders. Downloading again deletes files in these
folders, so keep a copy.

## Licences
Google lists the annotations as CC BY 4.0 and the images as CC BY 2.0.
Check the licence of any image you republish.
