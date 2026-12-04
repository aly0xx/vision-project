# Photo Sudoku Reader

CSCE 4603 course project. Reads a printed Sudoku from a phone photo, solves it and draws the answer back on the photo.

- Report: [report/Project_Report.pdf](report/Project_Report.pdf) (source: `report/report.html`)
- Project plan: [report/project_plan.pdf](report/project_plan.pdf)
- Dataset description: [data/README.md](data/README.md)

![solved](report/figures/solved_puzzle01_flip_rot-20.png)

## Results

Our photos (18 photos of one printed puzzle: the original plus rotated and flipped copies):

| | |
|---|---|
| Grid detection | 18/18 photos, mean corner error 0.08 cells |
| Empty / filled cells | 1458/1458 |
| Digit accuracy (KNN, SVM, MLP, each with and without PCA) | 576/576 real test digits for all six, validation 0.986 to 0.995 |
| Puzzles solved end to end | 18/18 |

Stress test (`stress_test.py`): 60 synthetic photos of 60 different puzzles, printed in 12 fonts never used for training, photographed by a simulated phone camera (easy, tilted 20-40 degrees, uneven light, curved page). These are not collected data and are never used for training or tuning; they show how far the pipeline generalises beyond our one puzzle.

| | easy | tilted | light | curved | all |
|---|---|---|---|---|---|
| Grid detection | 15/15 | 15/15 | 15/15 | 15/15 | 60/60 |
| Digit accuracy, KNN / SVM + PCA | 1.000 / 0.998 | 1.000 / 0.998 | 1.000 / 0.991 | 1.000 / 0.996 | 1.000 / 0.996 |
| Solved, homography only | 14/15 | 15/15 | 14/15 | 11/15 | 54/60 |
| Solved, with page flattening | 14/15 | 15/15 | 14/15 | 14/15 | 57/60 |

Stretch goals: tilted and curved pages (`flatten.py`), cell size from the Fourier spectrum (`fourier.py`, 18/18 real photos within 10 %), and a live video mode (`live.py`). See the report for details.

## Setup and running

Python 3 with OpenCV, NumPy, Matplotlib, scikit-learn and Pillow (the course venv `../.venv` has them). The stress-test photos use fonts that ship with Windows.

```
python main.py                      # everything: figures, training, evaluation, stress test, stretch goals, failure cases, solved photos
python reader.py path/to/photo.jpeg # solve one photo
python live.py                      # live mode on webcam 0 (q to quit); python live.py in.mp4 out.mp4 for a video file
python make_demo_video.py           # results/demo_video.mp4 (1.5 min; run main.py first)
python make_dataset_zip.py          # sudoku_dataset.zip for the submission
```

### Adding a new puzzle photo

```
python add_photo.py path/to/photo.jpg puzzle02   # copies it, writes suggested corners and digits
```

Check `results/check_puzzle02.png` and every digit in `data/ground_truth/puzzle02.txt` against the paper puzzle (the suggestions come from our own model). Run `augment.py` for rotated copies. List training puzzles in `data/train_puzzles.txt`: their real digits are added to training and all their photos leave the test set.

Figures and text results go to `results/`, trained models to `models/` (both not committed).

## Files

| File | What it does |
|---|---|
| `preprocess.py` | step 1: blur and adaptive threshold (compared with global and Otsu) |
| `grid.py` | step 2: grid corners from the largest contour, Hough fallback, Harris check |
| `warp.py` | step 3: perspective warp to 450x450 and 81 cells |
| `cells.py` | step 4: grid line removal, red ink mask, connected components, 28x28 digits |
| `synth_digits.py` | synthetic digits from Hershey and TrueType fonts |
| `dataset.py` | synthetic train/val (split by font) and real test digits |
| `classify.py` | step 5: KNN, SVM, MLP with and without PCA |
| `solver.py` | step 6: backtracking solver and solution counting |
| `reader.py` | full pipeline: orientation search, reading, solving, drawing |
| `evaluate.py` | all numbers for the report |
| `failures.py` | figures for the failure cases |
| `augment.py` | rotated and flipped copies of the photos |
| `run_checkpoint.py` | steps 1-4 only (25 Nov checkpoint) |
| `synth_photos.py` | synthetic stress-test photos: new puzzles, unseen fonts, simulated phone camera |
| `stress_test.py` | the evaluation numbers on the synthetic stress-test photos |
| `flatten.py` | stretch goal: follows the 20 grid lines and flattens a curved page |
| `fourier.py` | stretch goal: cell size and grid angle from the Fourier spectrum |
| `live.py` | stretch goal: live video mode with the answer drawn on the moving page |
| `make_demo_video.py` | builds the demo video |
| `add_photo.py` | adds a new photo with suggested labels to check |
| `main.py` | runs everything |

## Pipeline

### Step 1: threshold

![thresholds](report/figures/step1_thresholds.png)

### Step 2-3: find the grid and warp

![warp](report/figures/step3_warp.png)

### Step 4: remove grid lines and find digits

![lines removed](report/figures/step4_lines_removed.png)

![digits](report/figures/step4_digits.png)

### Step 5: classifiers

![training](report/figures/step5_training.png)

### Stretch goal: curved pages

![flatten](report/figures/flatten_example.png)

### Stretch goal: Fourier cell size

![fourier](report/figures/fourier_cell_size.png)

### Step 6: orientation, solve and draw

![mirrored](report/figures/failure4_mirrored_photo.png)

![solved](report/figures/solved_puzzle01.png)
