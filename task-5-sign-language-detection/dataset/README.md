# Datasets (not included)

## Letters: static ISL alphabet images
"ISL Hand Gesture Dataset", Mendeley Data: https://data.mendeley.com/datasets/n34wm8sb3x
(described as 26 signs with 550 images each). Download all, extract, and find the
folder that contains one sub-folder per letter.

## Words: ISL videos
INCLUDE (AI4Bharat / IIT Madras), CC BY 4.0: https://zenodo.org/records/4010759
Download only `Greetings_1of2.zip` and `Greetings_2of2.zip` (several GB) for
Hello and Thank You. `Pronouns` parts may provide I and You.

Smaller third-party copy of the greetings only (about 64 MB, Kaggle login needed):
https://www.kaggle.com/datasets/manojkumarcs28/indian-sign-language-greetings-video-dataset

## Words you record yourself
For words you cannot get from a dataset (Yes, No, Please, Sorry, Help, Stop, Good,
Bad, Love and others), record samples with `training/record_signs.py`.
Check the correct sign first at https://indiansignlanguage.org
Report these as self-collected data.

## Folders
`raw/letters/<A>/` images, `raw/words/<Word>/` videos or recordings.
`train/`, `validation/`, `test/` hold the extracted landmark files.
