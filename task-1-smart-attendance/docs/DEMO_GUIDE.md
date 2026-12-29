# Demonstration Guide

How to prepare and present the Smart Attendance system in a review: a checklist, a demo script, the screenshots to take, and answers to likely questions.

---

## 1. Before the demo

### 1.1 One day before (or the morning of)
- [ ] Charger plugged in, laptop sleep mode off, Windows notifications silenced.
- [ ] Close Zoom, Teams, the Camera app and any program that uses the webcam.
- [ ] `python -m utils.check_project` shows **0 problems**. Read every warning:
  - leftover test time window, other than your plan for the demo
  - today's attendance file containing test records
  - "RETRAIN NEEDED"
  - a student with few images (about 40+ is better, minimum 10)
- [ ] Student names in `dataset\students.csv` are spelled correctly (open the file in VS Code, not in Excel). The names appear in the records and the Excel export.
- [ ] 2 or 3 registered volunteers are present in the room, and everyone agreed to be shown.
- [ ] At least one person who is **not** registered, to show Unknown.
- [ ] Press Start once and then Stop: the first start loads the models (10 to 20 seconds). After that the demo start is faster.
- [ ] Run the demo once completely (section 3) and take the screenshots.
- [ ] Record a short screen video of the full flow as a backup.

### 1.2 Time window for the demo
The default window is 09:30 to 10:00. For a demo at another time, set a window that covers the demo in the **Settings** tab (for example from 30 minutes before to 30 minutes after) and press **Save settings**. Tell the reviewers that the window is configurable and that the default is 09:30 to 10:00. After the demo press **Reset time window to 09:30 - 10:00**.

To demonstrate **Absent** and the closing of the window you need a short window, for example start = now + 1 minute and end = now + 5 minutes.

### 1.3 After every rehearsal
- [ ] Reset the time window and save.
- [ ] Delete test attendance files, so the real data stays clean:
  `Remove-Item attendance_records\attendance_<date>.csv`
- [ ] `python -m utils.check_project` again.

---

## 2. Backup plans

| Problem during the demo | What to do |
|---|---|
| Camera does not open | Close other camera programs, try `camera_index` 1 in Settings, or show the recorded video and the screenshots. |
| A registered student is shown as Unknown | Improve the light on the face, move closer, face the camera. Explain that lighting changes the match distance, and show the distance in `python -m utils.live_recognition_demo`. |
| Window status is CLOSED | You forgot the demo window. Settings → set a window that covers now → Save. |
| Slow first start | Normal: TensorFlow loads the emotion model. Explain it while it loads. |
| Excel shows an error when exporting | The file is open. Close it, then export again. |
| Everything fails | Show the automated tests (`python -m utils.test_end_to_end`), the reports and the recorded video. |

---

## 3. Demo script (about 7 to 8 minutes)

| Time | What you do | What you say |
|---|---|---|
| 0:00 | Show the Dashboard | The system takes attendance with the webcam. It recognises registered students, predicts their emotion, records the time, and marks the others Absent after the window closes. |
| 0:30 | Show the architecture slide | Camera → Haar detection → LBPH recognition and emotion CNN → attendance manager → CSV. Everything is offline and both models are trained by this project. |
| 1:00 | **Settings** tab | The attendance window is configurable. The default is 09:30 to 10:00. (Set the demo window, Save.) |
| 1:30 | **Registration** tab (optional, use a volunteer who is ready) | A student is registered with consent. Five guided poses, quality checks, one face at a time, about 50 images. |
| 2:30 | **Training** tab | The status shows both models, accuracy, and whether retraining is needed. Training runs as a separate process, so the window stays responsive. (Do not train live unless there is time.) |
| 3:00 | Dashboard → **Start Attendance** before the window opens (if a short window is used) | NOT STARTED with a countdown, and nobody is recorded yet. |
| 3:30 | A volunteer looks into the camera | The green box and the name appear. The match distance is shown. After 5 consecutive recognitions the student is marked Present with the time and the emotion. |
| 4:00 | The same student stays | Duplicate attendance is prevented. |
| 4:15 | An unregistered person looks into the camera | The box is red and the label is Unknown. Nothing is recorded. |
| 4:30 | A smile or a surprised face | The emotion changes. The model has 56.5% accuracy on its test set, so mistakes happen. Webcam faces are often predicted as neutral. |
| 5:00 | Wait for the window to close (or show it in a recording) | At closing time the remaining registered students are marked Absent. A popup reports the number, and the camera stops. Absent is never written before the window ends. |
| 6:00 | **Records** tab | Present rows are green, Absent rows red. Verify, Export to Excel, open the file. |
| 7:00 | Close and reopen (optional) | After a restart the records are read again: no duplicates. |
| 7:30 | Limitations | No liveness detection, lighting sensitivity, moderate emotion accuracy, small evaluation. (see section 5) |

Tips:
- Explain what is happening while the camera is loading.
- Keep the Records tab and the CSV closed in Excel while the session is running.
- Do not read numbers off the slides that you cannot defend. All numbers must come from `reports/`.

---

## 4. Screenshot guide

Take screenshots with `Win + Shift + S` and save them in `docs\screenshots\`. Show only people who have agreed. Blur or avoid the faces of others.

| # | File name suggestion | What to show |
|---|---|---|
| 1 | `01_dashboard_idle.png` | Dashboard with the camera off, clock, attendance window |
| 2 | `02_not_started.png` | Dashboard with status NOT STARTED, the countdown and a face |
| 3 | `03_present_marked.png` | OPEN, green box with name and emotion, the Present list with a row |
| 4 | `04_unknown.png` | Red box labelled Unknown |
| 5 | `05_absent_popup.png` | The "Attendance closed. N student(s) marked Absent" popup, or the Absent list |
| 6 | `06_registration.png` | Registration tab during capture (progress bar) and the students table |
| 7 | `07_training.png` | Training tab with status and output |
| 8 | `08_records.png` | Records tab with green and red rows and the summary |
| 9 | `09_settings.png` | Settings tab with the time window |
| 10 | `10_excel_export.png` | The exported Excel file (Attendance and Summary sheets) |
| 11 | `11_project_structure.png` | VS Code explorer with the folder structure |
| 12 | `12_terminal_tests.png` | Terminal with the final lines of `test_end_to_end` and `check_project` |

Charts to include in the report or slides (already created by training, in `reports\`):
- `emotion_confusion_matrix.png`, `emotion_training_curves.png`
- `face_confusion_random.png`, `face_confusion_sequential.png`, `face_distance_histogram.png`

Only real screenshots and real charts go into the report. Never label a mock-up as a real output.

---

## 5. Likely questions and honest answers

**Why LBPH and not a deep-learning face model?**
LBPH trains in seconds on a few students, runs offline on a CPU laptop, and can be explained step by step. Deep face embeddings are more accurate for many students and varied lighting, and are the first item of the future scope.

**How does LBPH work?**
Each pixel is compared with its 8 neighbours to form a binary pattern. The face is divided into an 8x8 grid and each cell's pattern counts form a histogram. All histograms are joined into one vector. A new face is compared with the stored vectors, and the closest one gives the student and a distance. If the distance is above the threshold, the face is Unknown.

**How was the threshold chosen?**
Training computes FAR (unknown faces accepted) and FRR (known faces rejected) for many thresholds and suggests the one with the lowest sum. We then checked it live with the demo script, which shows each face's distance. The value is configurable in Settings.

**What accuracy does the face model have?**
100% on both the random split and the stricter sequential split of our own data. The test sets are small, taken in one session and one lighting, so this is not the expected classroom accuracy. We saw in live use that changed lighting increases the distance.

**What accuracy does the emotion model have?**
56.5% on the 7,178 FER-2013 test images. Happy (F1 0.80) and surprise (0.72) work well. Fear (0.21), sad (0.42) and the rare disgust class (0.36) are weak. FER-2013 labels are noisy and webcam faces are different from its images, so live emotion is less reliable.

**Why not use an emotion API?**
The project requires the model to be implemented and trained. We trained our own CNN on FER-2013.

**What stops a wrong recognition from marking a wrong student?**
Unknown faces are never marked, and a student is marked only after 5 consecutive recognitions. There is no undo for a wrong mark, so the threshold must be tuned carefully.

**How is Absent calculated and when?**
`absent = registered students - students with a record that day`, only after the attendance window has ended. Nobody is marked Absent before the end.

**What happens if the app is opened before, during or after the window?**
Before: the session waits, marking starts automatically at the start time. During: normal. After: attendance is closed, and Absent is written only through the explicit "Calculate Absent" action, so opening the app in the evening cannot mark everybody Absent by accident.

**How are duplicates prevented?**
In memory and in the CSV: one record per student per day. After a restart the day's file is read again.

**Can a photo of a student fool the system?**
Yes. There is no liveness detection. It is listed as a limitation and as future scope.

**What if the CSV is open in Excel?**
Writing fails. The student is not marked, an error is shown, and the next recognition retries after Excel is closed.

**How do I add a student, and when do I retrain?**
Registration tab: name, consent, capture about 50 images. Then train the face model again. Retrain whenever a student is added or removed or when images are added. The emotion model does not need retraining.

**How is privacy handled?**
Images stay on the laptop, consent is mandatory and recorded, a student can be deleted completely (folder, registry row, retrain), and the emotion output is only a prediction.

**Why did you use a thread?**
Loading models and reading the camera would freeze the window. A worker thread does that work and sends the latest frame and important events to the GUI.

**What would you improve with more time?**
Liveness detection, deep face embeddings, a stronger emotion model, several cameras and reports per student.