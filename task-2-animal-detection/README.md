# Task 2: Animal Detection and Classification System

Detects animals in images and videos using a fine-tuned YOLO26n model. Carnivores are shown with **red** boxes and other animals with **green** boxes. A Tkinter GUI shows previews, animal counts and a popup with the carnivore count.

## Features
- Multiple animal detection in images and videos
- Species name and confidence score on each box
- Total animal count and carnivore count
- Start and stop controls for video detection
- Saved output images, videos and CSV results

## Animal classes
- **Carnivores:** Lion, Tiger, Leopard, Cheetah, Fox, Crocodile
- **Others:** Cattle, Deer, Elephant, Horse, Rabbit, Goat, Sheep, Zebra, Giraffe

## Dataset
Subset of [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), downloaded and converted to YOLO format with a custom Python script.

**Download:** [Dataset on Google Drive] https://drive.google.com/drive/folders/1loppltii4BbOtcRqFBwocvHcYHaWZbH8

| Split | Images | Boxes |
|---|---|---|
| Train | 5815 | 10694 |
| Validation | 619 | 975 |
| Test | 1022 | 1687 |

## Model
YOLO26n with transfer learning: COCO-pretrained weights were fine-tuned on the 15 classes.

- Epochs: 1
- Image size: 640
- Batch size: 8
- Hardware: Intel Core i5-1235U CPU
- Training time: 1.85 hours
- Trained weights: `models/best.pt`

## Test results
| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.534 | 0.581 | 0.585 | 0.405 |

Per-class results and confusion matrices are in `outputs/results/test/`.

## Setup (Windows PowerShell, Python 3.11)
```powershell
git clone https://github.com/manisha-junare01/elevanceskills-internship.git
cd elevanceskills-internship\task-2-animal-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the application
The trained model is included, so the dataset is not needed to run the app.
```powershell
python run.py
```

## Train and evaluate
Extract `dataset.zip` into this folder, or download the data again:
```powershell
python training/prepare_dataset.py
```
Then run:
```powershell
python training/train_model.py --epochs 1
python training/validate_model.py
python training/test_model.py
```
Training overwrites `models/best.pt`.

## Project structure
| Folder | Contents |
|---|---|
| `src/` | GUI, detection, image and video processing |
| `training/` | Dataset preparation, training, validation, testing |
| `models/` | Trained model |
| `outputs/results/test/` | Test metrics and graphs |
| `screenshots/` | Application screenshots |

## Screenshots
![Main window](screenshots/01_main_window.png)
![Carnivore detection](screenshots/02_carnivore.png)
![Multiple animals](screenshots/04_multiple.png)
![Popup](screenshots/05_popup.png)
![Video detection](screenshots/06_video.png)

## Limitations
- Trained for only 1 epoch, so accuracy is moderate.
- Cattle, Goat and Tiger have the weakest results.
- Only the 15 listed animals are supported.
- Video counts are per frame, not unique animals.

## Licence note
Ultralytics YOLO is licensed under AGPL-3.0.
