# Animal Detection and Classification System

Detects animals in images and videos with a YOLO26n model that **you train**.
Carnivores get red boxes and other animals get green boxes.

**Not included:** the dataset and the trained weights. You create both below.

## Animals
Carnivores: Lion, Tiger, Leopard, Cheetah, Fox, Crocodile.
Others: Cattle (cows), Deer, Elephant, Horse, Rabbit, Goat, Sheep, Zebra, Giraffe.
Wolf is not used because it is not among this dataset's box classes.

## How it works
1. `prepare_dataset.py` downloads labelled photos.
2. `train_model.py` fine-tunes YOLO26n. This is **transfer learning**: training starts
   from weights already trained on the general COCO dataset, then learns our 15 animals.
   In your report, say "fine-tuned", not "trained from scratch".
3. The GUI loads `models/best.pt`. YOLO finds each box and names the species.
4. The name is looked up in `config.yaml` to decide if it is a carnivore.

## 1. Requirements
- Windows 10 or 11, **Python 3.11 (64-bit)**: https://www.python.org/downloads/
  Tick "Add python.exe to PATH" and keep "tcl/tk" selected.
- Internet, and several GB of free disk space.
- An NVIDIA GPU is strongly recommended for training. CPU works but is very slow.

## 2. Set up (PowerShell)
Extract the ZIP, open the `Animal_Detection_System` folder, then:

    py -3.11 -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Run the two activation lines again each time you open a new PowerShell window.

**NVIDIA GPU only:** get the matching command from
https://pytorch.org/get-started/locally/ and run it with `--upgrade --force-reinstall`.
Then check (it should print True):

    python -c "import torch; print(torch.cuda.is_available())"

## 3. Download and prepare the dataset

    python training/prepare_dataset.py
    python training/prepare_dataset.py --verify

The first run also downloads large annotation files, so be patient.
Open `dataset/preview` and check that the boxes sit on the animals.
More detail is in `dataset/README.md`.

## 4. Train

Quick trial first (1 epoch, only to see that everything works; accuracy will be poor):

    python training/train_model.py --epochs 1

Real training:

    python training/train_model.py
    python training/train_model.py --device 0    # force NVIDIA GPU
    python training/train_model.py --batch 4     # if out of memory

Result: `models/best.pt`. Every run overwrites it. Graphs are in `outputs/results/train*`.

**No GPU?** Use Google Colab: upload the project folder (with the dataset) to Drive,
choose a GPU runtime, `cd` into the folder, run `pip install ultralytics` and
`python training/train_model.py`, then download `models/best.pt` to your laptop.

## 5. Validate and test

    python training/validate_model.py
    python training/test_model.py
    python training/test_model.py --image "C:\path\to\photo.jpg"

Each split evaluation writes `metrics.csv`, a confusion matrix and curves to
`outputs/results/val*` or `test*`.

| Metric | Simple meaning |
|---|---|
| Precision | Of the boxes the model drew, how many were right |
| Recall | Of the real animals, how many it found |
| mAP50 | Overall score when a box must overlap the truth by at least 50% |
| mAP50-95 | Stricter score averaged over tighter overlaps |

Report your **test** numbers.

## 6. Run the application

    python run.py

**Image:** Upload Image, then Detect Animals. A popup shows the carnivore count.
Saved to `outputs/images`, with a CSV of detections in `outputs/results`.

**Video:** Upload Video, then Start Video Detection. Stop ends early. A popup follows.
Saved to `outputs/videos` (no sound).

**About video counts:** the numbers on screen are for the **current frame**.
The popup shows the **highest count in any single frame**. There is no tracking,
so these are not counts of unique animals. On a slow PC the preview plays slower.

## 7. Screenshots for your report
Press `Win + Shift + S` and save these into `screenshots/`:
main window, image result, popup, video running, confusion matrix, training graphs.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `py` not recognised | Reinstall Python 3.11 with the launcher and PATH enabled |
| Activate.ps1 is blocked | Run the `Set-ExecutionPolicy` line above |
| `No module named ...` | Activate `.venv`, then `pip install -r requirements.txt` |
| Trained model not found | Finish step 4 |
| Out of memory or paging file error | `--batch 2`, or set `workers: 0` in `config.yaml` |
| custom Python script database error | Update Microsoft Visual C++ Redistributable, restart, retry |
| Download stops | Run the script again; finished files are reused |
| Animals missed | Lower `confidence` in `config.yaml`, or train with more images |
| Wrong boxes | Raise `confidence` |
| Output video will not open | Play it with VLC |

## Limitations
- Only the 15 listed animals are learned. Others may be missed or mislabelled.
- Class balance and image variety affect accuracy.
- Do not use it for safety-critical wildlife warnings.

## Files
| File | Job |
|---|---|
| `src/gui.py` | Window, buttons, previews, popups |
| `src/detector.py`, `detector_types.py` | Loads your model, returns boxes |
| `src/image_processor.py` | Draws boxes, processes images |
| `src/video_processor.py` | Background video thread |
| `src/animal_config.py`, `animal_classifier.py` | Carnivore rules and counts |
| `src/utils.py` | Paths, config, file helpers |
| `training/` | Dataset, training, validation, testing |

Ultralytics is licensed under AGPL-3.0; check its terms before reusing this commercially.
