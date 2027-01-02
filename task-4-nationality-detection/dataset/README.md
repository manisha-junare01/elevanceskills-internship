# Datasets (NOT included)
Check each page's terms. Do not upload dataset images to GitHub.

## Emotion: FER-2013
- Original competition: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge
- Image-folder copy used here (community upload): https://www.kaggle.com/datasets/msambare/fer2013

Download (free Kaggle account), then extract so that you have
`dataset/emotion/train/happy/...` and `dataset/emotion/test/happy/...` (7 class folders each).

## Age: UTKFace (non-commercial research use only)
- Official page: https://susanqq.github.io/UTKFace/

Download "Aligned & Cropped Faces" and extract all parts into `dataset/age/`.
`.tar.gz` files: `tar -xzf FILE.tar.gz -C dataset/age`

## Clothing
No dataset is needed. The app uses OpenCV GrabCut.

## Verify
The prepare scripts check every image, print counts and write train/val/test CSV files.
Labels come from folder names (emotion) and file names (age).
