# Nationality Information, Emotion, Age and Dress Colour Detection

Nationality is typed or selected by the user. It is **never** guessed from the image.
Africa is a continent, not a nationality, so choose a country or region.

| Selection | Shown |
|---|---|
| India | Nationality, age, emotion, dress colour |
| United States | Nationality, age, emotion |
| African country or region | Nationality, emotion, dress colour |
| Other | Nationality, emotion |

## Setup (Windows 11 PowerShell)
Install **Python 3.11 (64-bit)** from https://www.python.org/downloads/ . Open this folder in VS Code, then Terminal:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python training/test_models.py
```

## Datasets
Follow [dataset/README.md](dataset/README.md).

## Prepare, train, evaluate
```powershell
python training/prepare_emotion_dataset.py
python training/train_emotion_model.py --epochs 1   # quick trial
python training/train_emotion_model.py              # full training
python training/evaluate_emotion_model.py
python training/prepare_age_dataset.py
python training/train_age_model.py
python training/test_models.py
```
Full training on a CPU can take many hours. A GPU (for example Google Colab) is much faster;
copy the `.pt` files back into `models/`. The first age training downloads ImageNet ResNet18 weights (internet needed).

Results are saved to `outputs/results/` (accuracy, precision, recall, confusion matrix, age MAE).

## Run
```powershell
python run.py
```
1. Click **Upload Image**.
2. Select or type the nationality.
3. Click **Analyse** and read the results.
4. Click **Save Result** to store the JSON and image in `outputs/`.

## How it works
Haar face detection, then a CNN (48x48 grayscale) for emotion, ResNet18 regression for age,
and GrabCut plus HSV voting on the area below the face for dress colour.

## Limitations
- Emotion is a guess from facial expression, not a person's real feelings.
- Age can be wrong by several years. Lighting, pose and dataset bias affect both models.
- Only the largest face is analysed.
- Dress colour can fail with busy backgrounds, skin-like clothing colours or hidden clothing.

## Troubleshooting
| Problem | Fix |
|---|---|
| `py -3.11` not found | Install Python 3.11, reopen VS Code |
| Script activation blocked | Run the `Set-ExecutionPolicy` line above |
| `ModuleNotFoundError` | Activate `.venv`, reinstall requirements |
| torch DLL error | Install the latest Microsoft Visual C++ Redistributable (x64) |
| "Model not trained yet" | Run the training scripts |
| No face found | Use a clear, front-facing photo |
| Out of memory | Lower `batch_size` in `config.yaml` |

## Upload to GitHub
Create an empty repository on GitHub, then:
```powershell
git init
git add .
git commit -m "Initial project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```
Datasets, weights and outputs are excluded by `.gitignore`.
