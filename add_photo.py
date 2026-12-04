# Adds a new puzzle photo to the dataset with suggested labels, so labelling a puzzle takes a minute:
#
#   python add_photo.py path/to/photo.jpg puzzle02
#
# 1. copies the photo to data/photos/puzzle02.jpeg (longest side shrunk to at most 1600 px)
# 2. finds the grid and writes the four corners to data/corners/puzzle02.txt
# 3. reads the digits and writes them to data/ground_truth/puzzle02.txt (0 = empty)
# 4. saves results/check_puzzle02.png: the corners on the photo and the read digits on the warped grid
#
# The labels come from our own model, so they must be checked by hand against the paper puzzle before the photo
# is used for evaluation (otherwise the test would partly grade the model with its own answers). Fix a wrong
# digit in the text file; fix wrong corners by editing the four "x y" lines (top-left, top-right, bottom-right,
# bottom-left). Then run augment.py for the rotated copies, and list the puzzle in data/train_puzzles.txt if it
# is a training puzzle.

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from augment import save_corners
from cells import unorient
from grid import order_corners
from reader import load_model, read_puzzle
from utils import DATA_DIR, PHOTOS_DIR, RESULTS_DIR

MAX_SIDE = 1600


def add_photo(src, name):
	img = cv2.imread(str(src))
	if img is None:
		raise SystemExit(f"cannot read {src}")
	scale = MAX_SIDE / max(img.shape[:2])
	if scale < 1:
		img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
	dest = PHOTOS_DIR / f"{name}.jpeg"
	if dest.exists():
		raise SystemExit(f"{dest} already exists - pick another name")
	cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

	result = read_puzzle(img, load_model())
	if result is None:
		print("no grid found: mark the 4 corners by hand in data/corners and type the digits in data/ground_truth")
		return
	corners = order_corners(result["corners"])
	save_corners(name, corners)
	grid = result["grid"]
	(DATA_DIR / "ground_truth" / f"{name}.txt").write_text("\n".join("".join(map(str, row)) for row in grid) + "\n")

	check = img.copy()
	cv2.polylines(check, [corners.astype(np.int32)], True, (0, 0, 255), max(2, img.shape[1] // 400))
	warped = result["warped"].copy()
	k, flip = result["orientation"]
	shown = unorient(grid, k, flip)
	for r in range(9):
		for c in range(9):
			if shown[r, c]:
				cv2.putText(warped, str(shown[r, c]), (c * 50 + 30, r * 50 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
							(0, 0, 255), 2, cv2.LINE_AA)
	h = 450
	check = cv2.resize(check, (int(check.shape[1] * h / check.shape[0]), h))
	RESULTS_DIR.mkdir(exist_ok=True)
	cv2.imwrite(str(RESULTS_DIR / f"check_{name}.png"), np.hstack([check, warped]))
	print(f"saved {dest.name}, corners and suggested ground truth ({int((grid > 0).sum())} givens, "
		  f"grid found by {result['method']})")
	print(f"CHECK results/check_{name}.png and every digit in data/ground_truth/{name}.txt against the paper")


if __name__ == "__main__":
	if len(sys.argv) != 3:
		raise SystemExit("usage: python add_photo.py photo.jpg puzzleNN")
	add_photo(Path(sys.argv[1]), sys.argv[2])
