# Builds the digit datasets: synthetic digits for training and validation (split by font), and real digits cut
# from the photos (labelled with the ground truth). Real digits are split by puzzle: puzzles listed in
# data/train_puzzles.txt are added to training, every other puzzle is test only. All photos of a puzzle (its
# rotated and flipped copies too) stay on the same side, so no test digit comes from a puzzle seen in training.

import re

import numpy as np

from cells import binarize_grid, process_cells, unorient
from grid import find_grid
from utils import DATA_DIR, PHOTOS_DIR, load_ground_truth, load_photo
from warp import split_cells, warp_grid


def known_orientation(name):
	flip = "_flip" in name
	match = re.search(r"rot(-?\d+)", name)
	angle = int(match.group(1)) if match else 0
	return round(angle / 90) % 4, flip


def upright_binary(img, name):
	corners, _ = find_grid(img)
	if corners is None:
		return None
	warped, _, _ = warp_grid(img, corners)
	k, flip = known_orientation(name)
	return unorient(binarize_grid(warped), k, flip)


def load_synthetic():
	data = np.load(DATA_DIR / "synthetic" / "digits.npz")
	X_train = data["X_train"].reshape(len(data["X_train"]), -1) / 255.0
	X_val = data["X_val"].reshape(len(data["X_val"]), -1) / 255.0
	return X_train, X_val, data["y_train"], data["y_val"]


SPLIT_FILE = DATA_DIR / "train_puzzles.txt"


def puzzle_id(name):
	return name.split("_")[0]


def train_puzzles():
	if not SPLIT_FILE.exists():
		return set()
	lines = [line.split("#")[0].strip() for line in SPLIT_FILE.read_text().splitlines()]
	return {line for line in lines if line}


def split_photos():
	"""(training photos, test photos), split by puzzle id."""
	photos = sorted(PHOTOS_DIR.glob("*.jpeg"))
	train = train_puzzles()
	return ([p for p in photos if puzzle_id(p.stem) in train],
			[p for p in photos if puzzle_id(p.stem) not in train])


def load_real(photos=None):
	"""Real digits from the given photos (default: the test photos)."""
	if photos is None:
		photos = split_photos()[1]
	X, y, names = [], [], []
	for path in photos:
		binary = upright_binary(load_photo(path), path.stem)
		if binary is None:
			continue
		truth = [v for row in load_ground_truth(path.stem) for v in row]
		digits = process_cells(split_cells(binary))
		for digit, label in zip(digits, truth):
			if digit is not None and label != 0:
				X.append(digit.ravel() / 255.0)
				y.append(label)
				names.append(path.stem)
	return np.array(X), np.array(y), names


if __name__ == "__main__":
	X_train, X_val, y_train, y_val = load_synthetic()
	print("synthetic train:", X_train.shape, "val:", X_val.shape)
	train_photos, test_photos = split_photos()
	X_real, _, train_names = load_real(train_photos) if train_photos else (np.zeros((0, 784)), None, [])
	print("real training digits:", X_real.shape, "from", len(set(train_names)), "photos")
	X_test, y_test, names = load_real(test_photos)
	print("real test digits:", X_test.shape, "from", len(set(names)), "photos")
	print("per digit:", np.bincount(y_test)[1:])
