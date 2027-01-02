# Task 5: AI-Based Sign Language Detection and Recognition System

Recognizes selected Indian Sign Language (ISL) letters and words from images and a live webcam. Built with MediaPipe, PyTorch, OpenCV and Tkinter.

## Features
- Letter recognition from uploaded images and webcam
- Word recognition from webcam movement
- Predicted sign and confidence score
- Hand landmarks and bounding box
- Detection allowed only from 6:00 PM to 10:00 PM (configurable)
- GUI with Start, Stop, Clear and Exit

## Supported signs
- **Letters (12):** A, B, C, G, H, I, J, N, S, T, Y, Z
- **Words (4):** Hello, Thank You, Yes, No

It does not recognize other signs or full sentences.

## How it works
1. **MediaPipe Hand Landmarker** (pretrained by Google) finds hand points.
2. **Letters:** a neural network trained in this project classifies the hand shape.
3. **Words:** an LSTM trained in this project classifies the movement over 30 frames.

## Dataset
**Download:** [Dataset on Google Drive](<DRIVE_LINK>)

| Data | Source |
|---|---|
| Letters | [ISL Hand Gesture Dataset](https://data.mendeley.com/datasets/n34wm8sb3x) |
| Hello, Thank You | Videos from [INCLUDE](https://zenodo.org/records/4010759) (Kaggle copy), plus self-recorded samples |
| Yes, No | Self-recorded samples |

Split: 70% train, 15% validation, 15% test.

## Results (test set)

### Letters (30 epochs, 249 samples)
| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 97.19% | 0.957 | 0.955 | 0.952 |

Precision, recall and F1 are macro averages.

### Words (60 epochs, <SAMPLES> samples)
| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| <ACCURACY> | <PRECISION> | <RECALL> | <F1> |

![Letters confusion matrix](outputs/results/letters_test_confusion.png)
![Words confusion matrix](outputs/results/words_test_confusion.png)

## Setup (Windows, Python 3.11)
```powershell
git clone https://github.com/manisha-junare01/elevanceskills-internship.git
cd elevanceskills-internship\task-5-sign-language
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
Trained weights are included in `models/saved_weights/`. The MediaPipe hand model downloads on first use.
```powershell
python run.py
```
- **Image:** Upload Image, then Detect Sign.
- **Webcam letters:** select Letters, start the webcam and hold the sign still.
- **Webcam words:** select Words, make the sign, then lower your hands out of view.

## Train again
Extract the dataset ZIP so that the `dataset` folder is inside the project, then run:
```powershell
python training/extract_landmarks.py --task letters
python training/train_model.py --task letters
python training/test_model.py --task letters
python training/extract_landmarks.py --task words
python training/train_model.py --task words
python training/test_model.py --task words
```

## Permitted hours
Change `start_time` and `end_time` in `config.yaml` (24-hour clock).

## Project structure
| Folder | Contents |
|---|---|
| `src/` | GUI, hand detection, models, webcam, time rule |
| `training/` | Data preparation, recording, training, testing |
| `models/` | Trained weights |
| `outputs/results/` | Metrics and confusion matrices |
| `screenshots/` | Application screenshots |

## Screenshots
![Main window](screenshots/01_main_window.png)
![Image letter A](screenshots/02_image_letter_A.png)
![Image letter B](screenshots/02_image_letter_B.png)
![Webcam letter N](screenshots/03_webcam_letter_N.png)
![Webcam signing](screenshots/04_webcam_signing.png)
![Time restriction](screenshots/05_time_restriction.png)

## Limitations
- Only 12 letters and 4 words. No hand was detected often enough for the other letters.
- Word data is very small.
- Letter photos come from similar conditions, so webcam accuracy can be lower than test accuracy.
- Face and body position are not used.
- Self-recorded signs may not work as well for other people.