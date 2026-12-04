# Packs the photos (and videos, if any), ground truth, corners, the train/test puzzle list and the dataset README
# into sudoku_dataset.zip for the submission. The synthetic stress photos are not collected data and are left out
# (synth_photos.py makes them again).

import zipfile

from utils import BASE_DIR, DATA_DIR


if __name__ == "__main__":
	out = BASE_DIR / "sudoku_dataset.zip"
	with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
		z.write(DATA_DIR / "README.md", "README.md")
		z.write(DATA_DIR / "train_puzzles.txt", "train_puzzles.txt")
		for folder in ["photos", "videos", "ground_truth", "corners"]:
			if not (DATA_DIR / folder).exists():
				continue
			for path in sorted((DATA_DIR / folder).iterdir()):
				z.write(path, f"{folder}/{path.name}")
	print(f"saved {out.name}")
