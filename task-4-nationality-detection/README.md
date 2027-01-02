# Task 4: Nationality Information, Emotion, Age and Dress Colour Detection

A Python Tkinter application that analyses a person's photo.
Nationality is selected by the user. It is **never** guessed from the image.
Africa is a continent, not a nationality, so a country or region is selected.

## Output rules
| Selection | Shown |
|---|---|
| India | Nationality, age, emotion, dress colour |
| United States | Nationality, age, emotion |
| African country or region | Nationality, emotion, dress colour |
| Other | Nationality, emotion |

## Technologies
Python 3.11, PyTorch, torchvision, OpenCV, Pillow, Tkinter.

| Component | Method | Dataset |
|---|---|---|
| Face detection | Haar cascade | Not needed |
| Emotion | CNN, 48x48 grayscale | FER-2013 |
| Age | ResNet18 regression | UTKFace (non-commercial research only) |
| Dress colour | GrabCut and HSV | Not needed |

## Results
| Model | Metric | Value |
|---|---|---|
| Emotion | Test accuracy | 21.4% |
| Age (1 epoch) | Test mean absolute error | 8.31 years |

The emotion model is **not reliable yet** and needs more training.
Emotion results in the screenshots should not be treated as correct.

## Screenshots
Nationality values below were selected for demonstration only.

### Home
![Home](screenshots/home.png)

### India
![India](screenshots/india.png)

### United States
![United States](screenshots/usa.png)

### Kenya
![Kenya](screenshots/kenya.png)

### Japan
![Japan](screenshots/japan.png)

### Smiling photo
![Smile](screenshots/emotion_smile.png)

### Normal expression
![Normal](screenshots/emotion_normal.png)

### No face found
![No face](screenshots/no_face.png)

## How to run
```powershell
cd task-4-nationality-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the datasets as explained in [dataset/README.md](dataset/README.md), then train and run:

```powershell
python training/prepare_emotion_dataset.py
python training/train_emotion_model.py
python training/evaluate_emotion_model.py
python training/prepare_age_dataset.py
python training/train_age_model.py
python run.py
```

Datasets and trained model weights are not included in this repository.

## Limitations
- Emotion is estimated from facial expression, not real feelings.
- Age is only an estimate.
- Only the largest face is analysed.
- Dress colour can be wrong with busy backgrounds or hidden clothing.
