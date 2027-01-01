# Task 3: Drowsiness Detection and Age Prediction

Detects people in images and videos, marks each as AWAKE or SLEEPING, estimates age and shows a pop-up with the sleeping people and their ages. Built with Python, PyTorch, OpenCV, YOLOv8 and Tkinter.

## Features
- Multiple people in one image or video frame
- Red box: sleeping. Green box: awake. Yellow box: eyes not readable
- Total, sleeping and awake counts with estimated age
- Image and video upload GUI

## How it works
| Step | Model | Training |
|---|---|---|
| Person detection | YOLOv8n | Pretrained (COCO) |
| Face and eye location | OpenCV YuNet | Pretrained |
| Awake or sleeping | MobileNetV3-Small | Fine-tuned from ImageNet weights on MRL Eye |
| Age estimation | MobileNetV3-Small | Fine-tuned from ImageNet weights on UTKFace |

## Screenshots

### GUI home
![GUI home](screenshots/01_gui_home.png)

### Awake
![Awake result](screenshots/02_awake_result.png)

### Sleeping with pop-up
![Sleeping result](screenshots/03_sleeping_result.png)

### Group
![Group result](screenshots/04_group_result.png)

### Video detection
![Video result](screenshots/05_video_result.png)

### Video pop-up
![Video pop-up](screenshots/06_video_popup.png)

## Results
Drowsiness test set (1,411 images: 69 awake, 1,342 sleeping):

| Metric | Value |
|---|---|
| Accuracy | 89.16% |
| Precision (sleeping) | 95.84% |
| Recall (sleeping) | 92.62% |
| F1 (sleeping) | 94.20% |
| Recall (awake) | 21.74% |
| Balanced accuracy | 57.18% |

| True / Predicted | Awake | Sleeping |
|---|---|---|
| Awake | 15 | 54 |
| Sleeping | 99 | 1243 |

Age estimation test MAE: **10.32 years** (1-epoch run).

## Setup and run (Windows PowerShell, Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

## Train and evaluate
Download the datasets first (see `dataset/README.md`).
```powershell
python -m training.prepare_dataset
python -m training.train_drowsiness_model --epochs 8
python -m training.evaluate_drowsiness_model --split test
python -m training.train_age_model --epochs 10
```

## Limitations
- The test set is strongly imbalanced, and awake eyes are often misclassified on it. Accuracy alone is misleading.
- Age estimates are rough.
- MRL Eye images are infrared, so colour photos may behave differently.
- A blink can be counted as sleeping. Video counts are per frame, without tracking.
- Small, turned, covered or dark faces may be missed.
- The task is meant for people in a vehicle; the system has not been validated in real driving conditions.

## Datasets
- [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html)
- [UTKFace](https://susanqq.github.io/UTKFace/), downloaded from a [Kaggle mirror](https://www.kaggle.com/datasets/jangedoo/utkface-new), non-commercial research only
