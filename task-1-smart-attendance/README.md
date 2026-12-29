# AI-Based Smart Attendance and Emotion Detection System

A desktop application that takes classroom attendance with a webcam. It detects faces, recognises registered students with a trained machine-learning model, predicts each student's facial emotion with a trained CNN, records attendance with date and time in a CSV file, and marks the remaining students Absent after the attendance window closes.

Data Science internship project, ElevanceSkills Technology (Task 1).
Author: Manisha Gajanan Junare, Computer Engineering, Vishwakarma Institute of Information Technology (VIIT), Pune.

Everything runs offline on a normal Windows laptop (CPU only). No cloud service or emotion API is used: both models are trained by this project.

---

## Contents

1. [Features](#1-features)
2. [Technology stack](#2-technology-stack)
3. [Installation](#3-installation-windows-11-powershell)
4. [Quick start](#4-quick-start)
5. [Project structure](#5-project-structure)
6. [Architecture and workflow](#6-architecture-and-workflow)
7. [Machine-learning models](#7-machine-learning-models)
8. [Datasets](#8-datasets)
9. [Attendance rules](#9-attendance-rules)
10. [GUI guide](#10-gui-guide)
11. [Configuration](#11-configuration)
12. [Testing](#12-testing)
13. [Troubleshooting](#13-troubleshooting)
14. [Limitations](#14-limitations)
15. [Future scope](#15-future-scope)
16. [Privacy and ethics](#16-privacy-and-ethics)
17. [Further documents](#17-further-documents)

---

## 1. Features

| Requirement | How it is implemented | Main file |
|---|---|---|
| Face detection | Haar Cascade on live webcam frames, box around each face, several faces per frame (up to 3 processed) | `core/face_detector.py` |
| Face recognition | LBPH model trained on each student's own images. Unknown faces are never marked. | `core/face_recognizer.py` |
| Emotion detection | Small CNN trained on FER-2013, 7 classes | `core/emotion_detector.py` |
| Automatic attendance | Present rows with name, ID, date, time, status, emotion. One record per student per day. | `core/attendance_manager.py` |
| Absent detection | Registered students minus recorded students, calculated only after the window closes | `core/attendance_manager.py` |
| Time restriction | Configurable window (default 09:30 to 10:00). Before: waiting. After: closed. | `utils/helpers.py` |
| CSV / Excel storage | Daily CSV (primary), Excel export, verification of records | `core/csv_store.py`, `core/attendance_reports.py` |
| GUI | Dashboard, Registration, Training, Records, Settings tabs. The camera runs on a background thread, so the window never freezes. | `gui/`, `core/session_controller.py` |

---

## 2. Technology stack

| Library | Version | Purpose |
|---|---|---|
| Python | 3.11.9 | Language |
| opencv-contrib-python | 4.9.0.80 | Webcam, Haar detection, LBPH recogniser (`cv2.face` exists only in the contrib build) |
| numpy | 1.26.4 | Arrays (pinned below 2.0 for TensorFlow 2.15) |
| pandas | 2.1.4 | Installed for data handling |
| scikit-learn | 1.4.2 | Train/test split, accuracy, precision/recall/F1, confusion matrices |
| tensorflow (CPU) | 2.15.1 | Emotion CNN (Keras) |
| Pillow | 10.3.0 | Showing camera frames in Tkinter |
| matplotlib | 3.8.4 | Confusion matrices, training curves, distance histogram |
| openpyxl | 3.1.2 | Excel export (the one library beyond the basic list: pandas cannot write .xlsx without it) |
| Tkinter | bundled with Python | Desktop GUI |

Never install `opencv-python` together with `opencv-contrib-python`: the two conflict.

---

## 3. Installation (Windows 11, PowerShell)

Open PowerShell in the project folder.

```powershell
python --version
```
It must print `Python 3.11.x`.

```powershell
python -m venv attendance_env
.\attendance_env\Scripts\Activate.ps1
```
If PowerShell refuses to run the script, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and activate again. The prompt must start with `(attendance_env)`.

Verify that the virtual environment is really used (the path must be inside `attendance_env`):
```powershell
python -c "import sys; print(sys.prefix)"
python -m pip --version
```

Install the dependencies:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt`:
```text
numpy==1.26.4
pandas==2.1.4
opencv-contrib-python==4.9.0.80
scikit-learn==1.4.2
tensorflow==2.15.1
Pillow==10.3.0
matplotlib==3.8.4
openpyxl==3.1.2
```

Check the installation and the webcam:
```powershell
python utils\check_environment.py
python utils\test_webcam.py
```
All checks must show `[PASS]`. In the webcam window press **Q** to close it.

---

## 4. Quick start

1. **Register students** (with their consent): GUI tab **Registration**, or `python -m utils.register_student_cli`. About 50 images per student.
2. **Train the face model**: GUI tab **Training**, button *Train Face Model* (or `python -m training.train_face_model`). Needs at least 2 students with 10 or more images each.
3. **Prepare the emotion model (one time)**:
   - Download FER-2013 (image-folder version) and place `train` and `test` in `dataset/emotions/` (see [Datasets](#8-datasets)).
   - `python -m utils.check_emotion_dataset`
   - `python -m training.train_emotion_model` (about 35 minutes on the CPU of the development laptop)
4. **Set the attendance window**: tab **Settings** (default 09:30 to 10:00).
5. **Run the application**:
   ```powershell
   python main.py
   ```
   On the Dashboard press **Start Attendance**.

Before a demo or review, run the checklist: `python -m utils.check_project`.

---

## 5. Project structure

```
smart_attendance/
├── main.py                      Starts the application
├── requirements.txt             Pinned dependencies
├── README.md                    This file
├── config/
│   ├── settings.json            All adjustable values
│   └── settings.py              Loads, validates, saves settings; resolves paths
├── core/                        The logic (no GUI code)
│   ├── camera.py                Webcam open/read/release
│   ├── face_detector.py         Haar detection and face cropping
│   ├── face_recognizer.py       LBPH train/save/load/predict
│   ├── emotion_detector.py      CNN load and predict
│   ├── student_registry.py      students.csv and image folders
│   ├── dataset_collector.py     Guided image capture with quality checks
│   ├── attendance_manager.py    All attendance rules
│   ├── csv_store.py             Daily CSV reading/writing
│   ├── attendance_reports.py    Summaries, Excel export, verification
│   └── session_controller.py    Background thread running the live pipeline
├── gui/                         Tkinter interface
│   ├── main_window.py           Window, tabs, status bar, dialogs
│   ├── dashboard_tab.py         Live attendance
│   ├── registration_tab.py      Register students, capture images
│   ├── training_tab.py          Train the models
│   ├── records_tab.py           View, export, verify records
│   ├── settings_tab.py          Time window and options
│   ├── widgets.py               Shared table and image helpers
│   └── app_context.py           Shared objects (settings, registry, manager)
├── training/
│   ├── train_face_model.py      LBPH training and evaluation
│   └── train_emotion_model.py   CNN training and evaluation
├── utils/                       Logging, helpers, tests and command-line tools
├── dataset/
│   ├── students/Student_001/... Face images, one folder per student (created by the app)
│   ├── students.csv             Registered students and recorded consent
│   └── emotions/train, test     FER-2013 (downloaded by you)
├── models/                      Trained models (created by training)
├── attendance_records/          attendance_YYYY-MM-DD.csv and exports/
├── reports/                     Confusion matrices, curves, JSON reports
├── logs/                        app.log
└── docs/                        TESTING.md, DEMO_GUIDE.md, screenshots/
```

Student folders use IDs (`Student_001`), not names. This avoids special characters in file paths and keeps names out of the image folders; the mapping is stored in `dataset/students.csv`.

---

## 6. Architecture and workflow

```
                    ┌────────────────────────────────────┐
                    │          GUI (Tkinter)             │
                    │ Dashboard | Registration | Training│
                    │ Records | Settings                 │
                    └───────────────┬────────────────────┘
                                    │ start / stop / events
                    ┌───────────────▼────────────────────┐
                    │ SessionController (background      │
                    │ thread, queues to the GUI)         │
                    └──┬────────┬──────────┬──────────┬──┘
                       │        │          │          │
              ┌────────▼──┐ ┌───▼─────┐ ┌──▼──────┐ ┌─▼───────────────┐
              │ Camera +  │ │ Face    │ │ Emotion │ │ AttendanceManager│
              │ Haar      │ │ LBPH    │ │ CNN     │ │ window, duplicate│
              │ detection │ │ model   │ │ model   │ │ Absent logic     │
              └───────────┘ └─────────┘ └─────────┘ └────────┬─────────┘
                                                              │
                                                     ┌────────▼────────┐
                                                     │ CSV / Excel     │
                                                     └─────────────────┘
```

**One-time preparation:** register students, capture images, train the face model, train the emotion model.

**Live attendance, for every camera frame:**
```
detect faces
for each face (up to 3):
    crop -> grayscale -> 200x200
    student, distance = LBPH(face)          # Unknown if distance > threshold
    emotion = CNN(face resized to 48x48)
    manager.process_recognition(student, emotion)
        - Unknown face                  -> nothing is written
        - window not open               -> refused
        - student already recorded      -> ignored
        - same student seen in 5 consecutive frames -> write Present row
every 0.5 s (GUI): manager.tick()
    - window closed and session was started -> write Absent rows
```

Heavy work (loading models, camera, recognition) happens on a worker thread. Only the newest frame is sent to the GUI, while important events (marked, error, stopped) are never dropped. A lock (`SynchronizedManager`) lets the GUI and the worker share the attendance manager safely.

---

## 7. Machine-learning models

### 7.1 Face detection: Haar Cascade
OpenCV scans the image with small windows and applies a chain of simple light/dark pattern tests (for example, eyes are darker than cheeks). Most windows are rejected in the first tests, so detection is fast on a CPU.
Settings: `scaleFactor 1.2`, `minNeighbors 5`, minimum face size 80 px. The frame is brightness-equalised before detection.
Limitation: works best on frontal, well-lit faces.

### 7.2 Face recognition: LBPH (Local Binary Patterns Histograms)

**Preprocessing:** face crop, grayscale, resize to 200x200, histogram equalisation (same steps for training and recognition). The camera image is mirrored, and the same mirrored camera is used everywhere.

**Feature extraction:**
1. For every pixel, compare it with its 8 neighbours (1 if the neighbour is brighter or equal, else 0) to get an 8-bit pattern.
2. Divide the face into an 8x8 grid and count the patterns in each cell (a histogram).
3. Join all histograms into one feature vector per image.

**Recognition:** the feature vector of the live face is compared with all stored vectors. The nearest one gives the student and a **distance** (lower = better match). If the distance is above the **threshold** (Settings tab), the face is shown as **Unknown** and is never marked.

**Training and evaluation** (`python -m training.train_face_model`): everything printed and saved comes from the actual run.

| Step | What it does |
|---|---|
| Random split | Stratified 80/20 split per student (seed 42). Optimistic, because consecutive webcam images are near-duplicates. |
| Sequential split | The last 20% of each student's images are the test set (a different pose stage). Stricter. |
| Unknown test | Leave-one-student-out: train without a student and measure the distances of that student's images. These faces are "unknown" to the model. |
| Threshold choice | For each threshold, FAR (unknown faces accepted) and FRR (known faces rejected) are computed. The threshold with the lowest FAR + FRR is suggested. |
| Final model | Trained on all images and saved to `models/face_lbph.yml` and `models/face_labels.json`. |

Outputs in `reports/`: `face_confusion_random.png`, `face_confusion_sequential.png`, `face_distance_histogram.png`, `face_model_report.json`.

**Results:** with our registered students the model reached **100.0%** on both the random split and the stricter sequential split. The test sets are small (exact counts in `reports/face_model_report.json`), all images were captured in the same session and lighting, and the "unknown" faces in the threshold analysis are other registered students, not strangers. Real classroom accuracy can be lower. In live use we saw that a different lighting condition raised a registered student's distance above the threshold, so images should be collected in the lighting where attendance is taken.

### 7.3 Emotion detection: CNN on FER-2013

**Dataset:** FER-2013, 48x48 grayscale faces, 7 classes: angry, disgust, fear, happy, neutral, sad, surprise.

**Preprocessing:** grayscale 48x48; pixel values 0 to 255 are divided by 255 inside the model (the live predictor passes raw pixels). Augmentation, active only in training: random horizontal flip, rotation (up to about 8%), zoom (10%).

**Data split:** 28,709 images in `train` (25,839 used for training, 2,870 for validation) and 7,178 images in `test`. The test set is used once, at the end. Class weights (square root of the inverse frequency) compensate for the rare `disgust` class (436 training images against 7,215 for `happy`).

**Architecture** (295,847 parameters):

| Block | Layers |
|---|---|
| Input | 48x48x1, rescaling (÷255), flip, rotation, zoom |
| 1 | Conv 32 → BatchNorm → ReLU → MaxPool → Dropout 0.25 |
| 2 | 2 x (Conv 64 → BatchNorm → ReLU) → MaxPool → Dropout 0.25 |
| 3 | 2 x (Conv 128 → BatchNorm → ReLU) → MaxPool → Dropout 0.25 |
| Head | Global average pooling → Dense 128 (ReLU) → Dropout 0.5 → Dense 7 (softmax) |

**Training:** Adam (learning rate 0.001), batch size 64, up to 30 epochs, ReduceLROnPlateau (halves the rate when the validation loss stops improving), EarlyStopping (patience 6 on validation accuracy). Our run completed all 30 epochs on the CPU (about 70 seconds per epoch). At epoch 30: training accuracy 55.3%, validation accuracy 56.2%.

**Results on the 7,178 FER-2013 test images (from our run):**

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| angry | 0.40 | 0.65 | 0.49 | 958 |
| disgust | 0.40 | 0.32 | 0.36 | 111 |
| fear | 0.44 | 0.14 | 0.21 | 1,024 |
| happy | 0.88 | 0.73 | 0.80 | 1,774 |
| neutral | 0.47 | 0.68 | 0.56 | 1,233 |
| sad | 0.48 | 0.38 | 0.42 | 1,247 |
| surprise | 0.68 | 0.78 | 0.72 | 831 |
| **Overall accuracy** | | | **56.5%** | 7,178 |

Interpretation: `happy` and `surprise` are recognised well; `fear`, `sad` and the rare `disgust` are weak. FER-2013 labels are noisy and the images differ from webcam images, so **live emotion predictions are less reliable than the test accuracy** (webcam faces are often predicted as neutral). The emotion column is supplementary information, not a measurement of how a person feels.

Outputs in `reports/`: `emotion_training_curves.png`, `emotion_confusion_matrix.png`, `emotion_model_report.json`.

---

## 8. Datasets

### 8.1 Student face dataset (collected by the application)
- Captured through the webcam in the **Registration** tab. Only one face may be in the frame, and frames that are too dark, too bright or blurry are rejected.
- Five guided poses (straight, slightly left, slightly right, slightly up, slightly down), about 50 images per student. Press **Next pose** between poses.
- Saved as 200x200 grayscale JPEG files in `dataset/students/Student_XXX/`.
- **Good practice:** sit 50 to 80 cm from the camera, light on the face (not behind it), vary the expression slightly, and collect part of the images in the room and lighting where attendance will be taken. Use *Add more images* for extra sessions.
- **Adding a student:** register them, then train the face model again. Retrain whenever a student is added or removed or when images are added.
- Consent is mandatory and recorded in `dataset/students.csv`.

### 8.2 Emotion dataset (FER-2013)
- Public dataset, available on Kaggle (image-folder version with `train` and `test` folders). It is **not included** in this project. Download it yourself and read the terms of use on the dataset page. It is used here only for educational purposes.
- Place it as:
  ```
  dataset/emotions/train/{angry,disgust,fear,happy,neutral,sad,surprise}/
  dataset/emotions/test/{angry,disgust,fear,happy,neutral,sad,surprise}/
  ```
- Check it with `python -m utils.check_emotion_dataset`.

---

## 9. Attendance rules

| Rule | Behaviour |
|---|---|
| Unknown face | Never marked. Shown as Unknown (red box). |
| Confirmation | A student must be recognised in 5 consecutive frames (each less than 2 seconds apart) before being marked, so one wrong frame cannot mark someone. |
| Duplicates | One record per student per day. Checked in memory and against the CSV, so restarting the application does not create duplicates. |
| Window start/end | The start time is included, the end time is not (09:30:00 is open, 10:00:00 is closed). |
| Absent | Registered students with no record are marked Absent **only after the window has ended**: `absent = registered - recorded`. |
| Missing file access | If the CSV is open in Excel and cannot be written, the student is **not** marked, an error is shown, and the next frame retries. |

**Behaviour by the time the application is used:**

| Situation | Behaviour |
|---|---|
| Start pressed before the window | The camera runs and the Dashboard shows NOT STARTED with a countdown. Nothing is recorded. Marking starts automatically when the window opens. |
| Start pressed during the window | Attendance is marked normally. |
| Window ends while the session is running | The session is finalised automatically: Absent rows are written, a popup shows the number of absent students, the camera stops. |
| Application opened after the window | Start shows "Attendance closed". Absent is **not** written automatically. Use **Records → Calculate Absent for today** (explicit action). |
| Application restarted during the window | Today's CSV is read again; students already recorded are not duplicated. |

The clock of the laptop is used, so it must be correct. Time and date are stored in the record at the moment of identification.

**CSV format** (`attendance_records/attendance_YYYY-MM-DD.csv`, UTF-8 with BOM so that Excel opens it correctly):

| Student_ID | Name | Date | Time | Status | Emotion |
|---|---|---|---|---|---|
| Student_001 | (name) | 2026-11-23 | 09:31:12 | Present | happy |
| Student_002 | (name) | 2026-11-23 | (empty) | Absent | (empty) |

(The table only shows the format.) Absent rows have no time and no emotion because the student was never identified.

**Viewing, exporting, verifying:**
```powershell
python -m utils.attendance_tools list              # dates with records
python -m utils.attendance_tools show 2026-11-23   # table in the terminal
python -m utils.attendance_tools open              # open today's CSV in Excel
python -m utils.attendance_tools export            # Excel file (Present green, Absent red, Summary sheet)
python -m utils.attendance_tools export-all        # all days in one workbook
python -m utils.attendance_tools verify            # integrity check
```
The same actions are buttons in the **Records** tab. `verify` checks the column headings, duplicates, unregistered IDs, names that differ from the registry, dates that do not match the file, invalid statuses, Present rows without a time, Absent rows with a time, and Present times outside the current window.

---

## 10. GUI guide

| Tab | What it does |
|---|---|
| **Dashboard** | Live webcam view with face boxes, name and emotion. Detected-student panel (name, ID, match distance, emotion, attendance message). Date and time, attendance window with status (NOT STARTED / OPEN / CLOSED) and countdown. Summary (registered, present, not yet marked, absent). Lists of present students and of students not yet marked (becomes the Absent list after the window closes). **Start Attendance** and **Stop Attendance** buttons. |
| **Registration** | Register a student (name + consent), guided image capture with progress bar, table of registered students with image counts and status, *Add more images* for an existing student. |
| **Training** | Status of both models (training date, accuracy, whether retraining is needed), *Train Face Model*, *Train Emotion Model*, live training output, cancel button. Training runs as a separate process, so the window never freezes. |
| **Records** | Records by date (Present green, Absent red), summary, list of all days, *Export to Excel*, *Export all days*, *Open CSV*, *Open folder*, *Verify*, *Calculate Absent for today*. |
| **Settings** | Attendance start and end time (validated), match threshold, emotion on/off, camera number, images per student, reset to the default window. Saved to `config/settings.json`. |

Messages: errors and warnings appear as dialogs, results of actions in the colour-coded status bar at the bottom (green success, orange warning, red error). The camera cannot be used by two tabs at the same time: starting attendance disables registration capture and the reverse.

---

## 11. Configuration

`config/settings.json`. Paths are relative to the project folder, so the project works from any folder or drive. The Settings tab edits the most important values.

| Key | Meaning |
|---|---|
| `attendance_window.start_time`, `end_time` | 24-hour `HH:MM`, default `09:30` and `10:00` |
| `camera_index` | 0 for the built-in camera, 1 for an external one |
| `face_detection.*` | Haar parameters (`scale_factor`, `min_neighbors`, `min_face_size`) |
| `face_recognition.confidence_threshold` | Maximum LBPH distance for an accepted face. Lower = stricter. |
| `face_recognition.images_per_student` | Images captured per registration session (default 50) |
| `face_recognition.image_size`, `test_split` | Face size (200) and the test fraction used in evaluation (0.2) |
| `emotion.enabled`, `emotion.image_size` | Emotion on/off, model input size (48) |
| `paths.*` | Locations of dataset, models, records, reports and log |

**Choosing the threshold:** start with the value suggested by `training.train_face_model`, then check live with `python -m utils.live_recognition_demo`, which shows each face's distance. The threshold must be above the distances of registered students and below the distances of other people. Our final value was 50.0.

---

## 12. Testing

Ten automated test scripts plus a pre-demo checklist are included. Details, the 15 test scenarios, manual procedures and the result table are in [`docs/TESTING.md`](docs/TESTING.md).

```powershell
python -m utils.test_attendance_manager     # all attendance rules with a fake clock
python -m utils.test_end_to_end             # real models + real saved images, end to end
python -m utils.check_project               # run before a demo
```

---

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `Defaulting to user installation` during `pip install` | The virtual environment is not used. Recreate it and check `python -m pip --version` (see Installation). |
| `ModuleNotFoundError: core / gui / config / utils` | Run from the project folder, with `python -m ...` or `python main.py`. |
| `cv2.face` missing | `pip uninstall -y opencv-python`, then `pip install opencv-contrib-python==4.9.0.80`. |
| Camera cannot be opened | Close Zoom, Teams and the Camera app. Check Windows camera privacy settings and `camera_index`. |
| A registered student is shown as Unknown | Check the distance with the live demo. Add images in the current lighting (*Add more images*), retrain, or raise the threshold carefully. |
| Another person is accepted | Lower the threshold, or add more images and retrain. |
| "Cannot write ..." for the CSV | The file is open in Excel. Close it, the application retries by itself. |
| "RETRAIN NEEDED" in the Training tab | A student was added or removed. Press *Train Face Model*. |
| Window does not fit the screen | Reduce `VIDEO_WIDTH` and `VIDEO_HEIGHT` in `gui/dashboard_tab.py` and `gui/registration_tab.py`. |
| Details of an error | `logs/app.log` |

---

## 14. Limitations

- **No liveness detection:** a printed photo or a phone screen can be accepted as a person.
- **Classical methods:** Haar detection and LBPH recognition are sensitive to lighting, head angle and strong shadows. They are suited to small groups; very large classes need stronger models.
- **Lighting changes** between registration and use raise the distance of registered students. Collect images where attendance is taken and retrain when conditions change.
- **Small evaluation:** the face model was evaluated on small test sets from a single session, and the unknown-face analysis used other registered students instead of strangers. The reported 100% must not be read as the expected classroom accuracy.
- **Emotion model accuracy is moderate** (56.5% on FER-2013). `fear`, `sad` and `disgust` are weak, and live webcam faces are often predicted as neutral. FER-2013 labels are noisy.
- **One camera, one room.** Faces far from the camera (smaller than 80 px) are not detected, and at most 3 faces per frame are processed.
- **Laptop clock:** all times come from the system clock.
- **Absent after late opening** is calculated only by an explicit action, by design.
- A student registered after a session was finalised is not retroactively handled.

---

## 15. Future scope

- Liveness detection (blink or head-movement check) against photo spoofing.
- Deep face embeddings (for example a pretrained FaceNet-style model) for better accuracy with many students and varied lighting.
- A stronger emotion model (transfer learning, additional datasets) and temporal smoothing of emotions.
- Several cameras or classrooms, a student database and a web dashboard.
- Automatic reports and attendance statistics per student and per month, and e-mail notifications.
- Encrypted storage of face images and automatic deletion on request.

---

## 16. Privacy and ethics

- Face images are stored **only on the local computer** and are used only for attendance. Nothing is uploaded.
- Registration requires explicit consent, which is recorded in `dataset/students.csv`.
- To remove a student completely: delete their folder in `dataset/students/`, delete their row in `dataset/students.csv`, and train the face model again.
- The emotion output is a statistical prediction, not a fact about a person, and should not be used for decisions about people.
- The FER-2013 dataset is used for education; check its terms before any other use.
- `.gitignore` should exclude `dataset/students/`, `dataset/students.csv`, `models/`, `attendance_records/` and `logs/` if the project is put under version control.

---

## 17. Further documents

- [`docs/TESTING.md`](docs/TESTING.md): automated tests, 15 test scenarios, manual procedures, result table
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md): pre-demo checklist, demo script, screenshot guide, likely questions with honest answers