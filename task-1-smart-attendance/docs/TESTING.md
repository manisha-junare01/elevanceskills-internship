# Testing Guide

This document explains how the Smart Attendance system is tested: the automated test scripts, the 15 test scenarios, how to run each scenario by hand, and a result table to fill in.

Rules for this document:
- The result table is **empty on purpose**. Fill it only with what you actually observed.
- Never write a "Pass" for a scenario you did not run.

---

## 1. Test environment (fill in)

| Item | Value |
|---|---|
| Laptop / CPU | |
| Windows version | Windows 11 |
| Python | 3.11.9 |
| Webcam | |
| Number of registered students | |
| Date of testing | |
| Tester | |

---

## 2. Automated tests

Run everything from the project folder with the virtual environment active (`(attendance_env)` in the prompt).

| Command | What it tests | Final line when it passes |
|---|---|---|
| `python utils\check_environment.py` | Python, libraries, LBPH, Haar file, Tkinter | `All checks passed.` |
| `python -m utils.test_foundation` | Settings loading and validation, folders, logging, time-window logic | `Phase 3 foundation is working.` |
| `python -m utils.test_dataset_module` | Student registry, consent, quality checks, image capture logic, one-face rule | `Phase 4 modules are working (live webcam test is next).` |
| `python -m utils.test_recognizer_module` | LBPH train/save/load, Unknown threshold, corrupted model | `Face recognizer module is working.` |
| `python -m utils.test_emotion_module` | Emotion model errors, loading, valid predictions | `Emotion detector module is working.` |
| `python -m utils.test_attendance_manager` | All attendance rules with a fake clock (window, duplicates, Absent, restart, locked file) | `Attendance manager is working.` |
| `python -m utils.test_attendance_reports` | Listing, Excel export, verification | `Attendance reports are working.` |
| `python -m utils.test_session_controller` | Background engine with a fake camera and fake models (errors, stop, camera loss) | `Session controller is working.` |
| `python -m utils.test_gui_smoke` | The real window with temporary data (tabs, settings, records, registration validation) | `GUI smoke test passed.` |
| `python -m utils.test_end_to_end` | Real trained models + real saved images through the full engine, CSV, verify, Excel (writes to a temporary folder) | `End-to-end test passed.` |
| `python -m utils.check_project` | Pre-demo checklist (settings, students, models, camera) | `0 problem(s)` |

Run all the tests one after the other:
```powershell
foreach ($m in "utils.test_foundation","utils.test_dataset_module","utils.test_recognizer_module","utils.test_emotion_module","utils.test_attendance_manager","utils.test_attendance_reports","utils.test_session_controller","utils.test_gui_smoke","utils.test_end_to_end") {
    Write-Host "=== $m ===" -ForegroundColor Cyan
    python -m $m
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $m" -ForegroundColor Red }
}
```
Notes:
- The tests use temporary folders and temporary settings. They do not change your real attendance records, settings or dataset.
- `test_gui_smoke` needs a normal desktop (a window opens for a moment).
- `test_emotion_module` and `test_end_to_end` need the trained models and take longer (TensorFlow loads).

Automated tests cannot judge live accuracy. Scenarios 1, 2, 3 and 11 must also be tried with the real webcam (see section 4).

---

## 3. The 15 scenarios and how they are covered

| # | Scenario | Automated coverage | Manual test |
|---|---|---|---|
| 1 | Registered student recognition | `test_end_to_end` (real model, saved images) | Yes (4.1) |
| 2 | Unknown person detection | `test_attendance_manager`, `test_end_to_end` (noise image) | Yes (4.2) |
| 3 | Multiple faces | `test_dataset_module` (two faces are not saved at registration) | Yes (4.3) |
| 4 | Duplicate attendance prevention | `test_attendance_manager`, `test_end_to_end` | Yes (4.4) |
| 5 | Attendance during the permitted time | `test_attendance_manager` | Yes (4.5) |
| 6 | Attendance before the permitted time | `test_attendance_manager` | Yes (4.5) |
| 7 | Attendance after the permitted time | `test_attendance_manager` | Yes (4.5) |
| 8 | Present student recording | `test_attendance_manager`, `test_end_to_end` | Yes (4.6) |
| 9 | Absent student calculation | `test_attendance_manager`, `test_attendance_reports` | Yes (4.7) |
| 10 | CSV file generation | `test_attendance_manager`, `test_attendance_reports` | Yes (4.8) |
| 11 | Emotion prediction | `test_emotion_module`, `test_end_to_end` | Yes (4.9) |
| 12 | Webcam failure handling | `test_session_controller` (cannot open, lost during run) | Yes (4.10) |
| 13 | Model loading errors | `test_recognizer_module`, `test_emotion_module`, `test_session_controller` | Yes (4.11) |
| 14 | GUI functionality | `test_gui_smoke` | Yes (4.12) |
| 15 | Restarting the application | `test_attendance_manager` | Yes (4.13) |

---

## 4. Manual test procedures

Preparation for the manual tests:
1. Close the application and Excel.
2. Run `python -m utils.check_project`.
3. Delete today's test file if it exists: `Remove-Item attendance_records\attendance_<today>.csv`.
4. In the Settings tab set a window that covers the test time (for example start = now + 1 minute, end = now + 6 minutes) and press **Save settings**.
5. When you finish, press **Reset time window to 09:30 - 10:00**, save, and delete the test records again.

### 4.1 Registered student recognition
1. Dashboard → **Start Attendance** (wait for "Attendance is running").
2. A registered student looks into the camera.

Expected: green box with the student's name, then "Confirming ... (n/5)", then "... marked Present at HH:MM:SS". The student appears in the Present list.

### 4.2 Unknown person
1. With attendance running, show a person who is not registered (or a different, unregistered face).

Expected: red box labelled **Unknown**, the attendance message says "Unknown face - not marked", no row is added, the Present list does not change.

### 4.3 Multiple faces
- **Registration:** during image capture let a second person enter the frame. Expected: both boxes turn red and the message says only one person may be in the frame. No image is saved while two faces are visible.
- **Dashboard:** two registered students stand in the frame together. Expected: both are boxed and named, and both are marked after 5 consecutive recognitions each. The detected-student panel shows the largest face and "+1 more". Faces smaller than 80 px or turned away may not be detected (a limitation of Haar detection).

### 4.4 Duplicate prevention
1. After a student has been marked, let the same student stay in front of the camera for 10 seconds.

Expected: the message says the student is already recorded today. The CSV still has one row for that student (check with `python -m utils.attendance_tools show`).

### 4.5 Time window (scenarios 5, 6, 7)
Use a window of start = now + 1 minute and end = now + 5 minutes.
1. **Before:** press Start Attendance now. Expected: status NOT STARTED, countdown "Opens in ...", a registered face gives "Attendance has not started" and no record.
2. **During:** wait until the status turns OPEN. A registered face is marked Present.
3. **After:** wait until CLOSED. Expected: marking is refused, and if the session was running, a popup reports the Absent students and the camera stops. Press Start Attendance again: a popup says attendance is closed.

### 4.6 Present recording
Check one Present row in the CSV or the Records tab: Student_ID, Name, Date (today), Time (HH:MM:SS, inside the window), Status = Present, Emotion filled (or empty if emotion detection is off).

### 4.7 Absent calculation
1. Let at least one registered student not appear during the window.
2. After the window closes, check that this student has a row with Status = Absent, an empty Time and an empty Emotion, and that nobody who was Present was changed.
3. Also check that **no Absent row exists before the window ends**: during the window, the lower list is titled "Not yet marked".
4. Application opened after the window: Start shows "closed" and no Absent rows are written. Records → **Calculate Absent for today** writes them after confirmation. Before the window ends this button shows "Not allowed yet".

### 4.8 CSV generation
1. The file `attendance_records\attendance_YYYY-MM-DD.csv` exists and has the headings `Student_ID,Name,Date,Time,Status,Emotion`.
2. Open it in Excel. Names must display correctly.
3. `python -m utils.attendance_tools verify` reports no problems.
4. Records tab → **Export to Excel** creates `attendance_records\exports\attendance_YYYY-MM-DD.xlsx` with an Attendance sheet (Present green, Absent red) and a Summary sheet.
5. With the CSV open in Excel during a session, a new Present record cannot be written: the status bar shows an error, the student is not marked, and after closing Excel the next recognition saves it.

### 4.9 Emotion prediction
1. With attendance running, show a clear smile, a neutral face and a surprised face.
2. Expected: the emotion is shown next to the name and in the detected-student panel, and the most common emotion during the confirmation frames is saved in the CSV.
3. Record honestly what you see. The model reaches 56.5% on FER-2013 test images, and webcam faces are often predicted as neutral. Smiling and surprise are usually recognised better than sad or fear.

### 4.10 Webcam failure
1. Open the Windows Camera app (it keeps the camera busy), then press Start Attendance. Expected: an error message "Could not open camera ...", the buttons reset, no crash.
2. With an external USB webcam: start attendance and unplug the camera. Expected: an error message, attendance stops, and the buttons return to their normal state.
3. Check that the camera light is off after every case.

### 4.11 Model loading errors
Do this with the application closed, and restore the files afterwards.
1. Rename `models\face_lbph.yml` to `face_lbph.yml.bak`, start the app, press Start Attendance. Expected: an error saying the face model files were not found and that the model must be trained. Rename the file back.
2. Rename `models\emotion_cnn.keras` to `emotion_cnn.keras.bak`. Expected: attendance still starts, and the message says emotion detection is off. The Emotion column stays empty. Rename the file back.
3. Corrupted model files are covered by the automated tests (`test_recognizer_module`, `test_emotion_module`).

### 4.12 GUI functionality
Go through every control once and tick it:

| Control | Expected |
|---|---|
| Dashboard clock, window status, countdown | Update every second |
| Start / Stop Attendance | Camera starts and stops, buttons switch state |
| Registration: consent unchecked | Registration refused |
| Registration: invalid name | Refused with a message |
| Registration: capture, Next pose, Stop capture | Images saved, table shows the count |
| Add more images to selected student | Works for the selected student |
| Training: Train Face Model | Output appears, window stays responsive, status updated |
| Records: date list, table, summary | Correct rows and colours |
| Records: Export, Open CSV, Open folder, Verify | Each works |
| Settings: invalid time, end before start | Rejected with a message, nothing saved |
| Settings: Save, Reset | Saved; the Dashboard shows the new window |
| Closing the window while attendance is running | Asks for confirmation, then releases the camera |

### 4.13 Restart
1. Mark at least one student, then close the application.
2. Start it again and press Start Attendance.
3. Expected: the Dashboard lists already show today's records; the same student is "already recorded today" and no duplicate row appears. The Records tab shows the same data as before.

---

## 5. Result table (fill in)

| # | Scenario | Result (Pass / Fail / Not tested) | Date | Notes (what you observed) |
|---|---|---|---|---|
| 1 | Registered student recognition | | | |
| 2 | Unknown person detection | | | |
| 3 | Multiple faces | | | |
| 4 | Duplicate prevention | | | |
| 5 | During the permitted time | | | |
| 6 | Before the permitted time | | | |
| 7 | After the permitted time | | | |
| 8 | Present recording | | | |
| 9 | Absent calculation | | | |
| 10 | CSV generation | | | |
| 11 | Emotion prediction | | | |
| 12 | Webcam failure | | | |
| 13 | Model loading errors | | | |
| 14 | GUI functionality | | | |
| 15 | Restart | | | |

### Automated tests (fill in)

| Script | Result | Date |
|---|---|---|
| check_environment | | |
| test_foundation | | |
| test_dataset_module | | |
| test_recognizer_module | | |
| test_emotion_module | | |
| test_attendance_manager | | |
| test_attendance_reports | | |
| test_session_controller | | |
| test_gui_smoke | | |
| test_end_to_end | | |

---

## 6. Known issues and observations (fill in)

Write real observations here, for example the lighting effect on the match distance, emotions that were often wrong, a face that was not detected at a distance. Honest notes are better in a review than a table of only "Pass".

| Observation | What was done about it |
|---|---|
| | |