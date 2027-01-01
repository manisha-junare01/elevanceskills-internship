# AI-Based Drowsiness Detection and Age Prediction System

Pipeline: YOLOv8n (people) -> YuNet (face, eyes) -> your eye model (AWAKE/SLEEPING)
and your age model.

## Setup (Windows 11, Python 3.11 64-bit from python.org)
Open the project folder in VS Code, then open a PowerShell terminal.
```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Datasets
```powershell
curl.exe -L -o mrl.zip http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip
Expand-Archive mrl.zip -DestinationPath dataset\raw
python -m training.prepare_dataset
```
The script prints the class counts for each split. Verify that all six appear.
Splits are by person (about 70/15/15 of people, so image percentages differ).
Images are resized to 96x96 during loading.

For age, download UTKFace from https://susanqq.github.io/UTKFace/ (Aligned&Cropped), then:
```powershell
tar -xzf "$HOME\Downloads\UTKFace.tar.gz" -C dataset\age_estimation
```

## Train, validate, test
Run all commands from the project folder.
```powershell
python -m training.train_drowsiness_model --epochs 8
python -m training.evaluate_drowsiness_model --split val
python -m training.evaluate_drowsiness_model --split test
$img = (Get-ChildItem dataset\drowsiness\test\sleeping\*.png | Select-Object -First 1).FullName
python -m training.test_drowsiness_model $img
python -m training.train_age_model --epochs 10
```
Training on a CPU can take hours. The first run needs internet.

## Run
```powershell
python run.py
```
- Image: Upload Image, then Detect Image. Results go to `outputs/images` and `outputs/results`.
- Video: Upload Video, then Start Video Detection. Output goes to `outputs/videos` (no audio).
- Screenshots: press Win+Shift+S and save into `screenshots/`. Capture an awake case,
  a sleeping case, a group, a video, and the evaluation output.

## What the results mean
- RED = sleeping, GREEN = awake, YELLOW = unknown (face or eyes not readable).
  Total = sleeping + awake + unknown.
- SLEEPING means "eyes closed in this frame". A blink can count. It is not a medical or safety test.
- Video counts are for the current frame. The final popup shows the frame with most sleeping
  people. There is no tracking, so these are not unique people.
- Far, turned, covered or dark faces may be missed. Sunglasses hide eyes.
- MRL is infrared, so accuracy on normal colour photos will likely be lower than test accuracy.

## Troubleshooting
- `py -3.11` not found: install Python 3.11, reopen VS Code.
- `No module named src`: run commands from the project folder.
- Missing .pt file: train that model first.
- yunet.onnx error: delete it, download manually from
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  and save as `models\saved_weights\yunet.onnx`.
- Torch install error: use 64-bit Python.
- Too slow video: raise `video_frame_step` in config.yaml.

## GitHub
Create an empty repository, then:
```powershell
git init
git add .
git commit -m "Drowsiness detection project"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
git push -u origin main
```
Datasets and weights are excluded by .gitignore. Ultralytics is AGPL-3.0 licensed.

## Status
No model has been trained or accuracy measured by the project author. Record your own results.
