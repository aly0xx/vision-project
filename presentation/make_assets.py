# Copies the figures the presentation uses into presentation/assets, makes the before/after images for the
# flattening slide, embeds the two demo photos as data URLs (so the in-browser threshold and warp demos can read
# their pixels when the deck is opened from disk), and re-encodes the demo video to H.264 for the browser.
#
#   python presentation/make_assets.py     (after main.py and make_demo_video.py)

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from augment import load_corners  # noqa: E402
from flatten import PAD, SIZE, draw_regular_grid, flatten  # noqa: E402
from grid import find_grid, order_corners  # noqa: E402
from synth_photos import OUT_DIR  # noqa: E402
from utils import PHOTOS_DIR, RESULTS_DIR, load_photo  # noqa: E402
from warp import warp_grid  # noqa: E402

ASSETS = HERE / "assets"
FIGURES = ["step1_thresholds.png", "step2_grid.png", "step3_warp.png", "step4_lines_removed.png", "step4_digits.png",
		   "step5_training.png", "step5_confusion.png", "synthetic_raw.png", "failure1_hough_curved_page.png",
		   "failure2_broken_stroke.png", "failure3_digit_cut_by_margin.png", "failure4_mirrored_photo.png",
		   "failure5_page_edge.png", "failure6_unseen_font_three.png", "flatten_example.png", "fourier_cell_size.png",
		   "stress_results.png", "solved_puzzle01.png", "solved_puzzle01_flip_rot-20.png",
		   "stress_solved_synth20_tilted.jpg", "stress_solved_synth50_curved.jpg", "stress_solved_synth01_easy.jpg"]


def data_url(path):
	return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def main():
	ASSETS.mkdir(exist_ok=True)
	for name in FIGURES:
		if (RESULTS_DIR / name).exists():
			shutil.copy(RESULTS_DIR / name, ASSETS / name)
		else:
			print("missing", name)

	# trim the white margin matplotlib leaves around the single-panel figure
	fig = cv2.imread(str(ASSETS / "failure5_page_edge.png"))
	ys, xs = np.where(fig.min(axis=2) < 245)
	cv2.imwrite(str(ASSETS / "failure5_page_edge.png"), fig[max(ys.min() - 8, 0):ys.max() + 8, max(xs.min() - 8, 0):xs.max() + 8])

	# before / after flattening (same curved stress photo as the report figure)
	img = load_photo(OUT_DIR / "synth50_curved.jpeg")
	corners, _ = find_grid(img)
	_, H, _ = warp_grid(img, order_corners(corners))
	T = np.array([[1, 0, PAD], [0, 1, PAD], [0, 0, 1]], np.float64) @ H
	padded = cv2.warpPerspective(img, T, (SIZE + 2 * PAD, SIZE + 2 * PAD), borderMode=cv2.BORDER_REPLICATE)
	flat, _ = flatten(img, H)
	cv2.imwrite(str(ASSETS / "flatten_before.png"), draw_regular_grid(padded[PAD:PAD + SIZE, PAD:PAD + SIZE]))
	cv2.imwrite(str(ASSETS / "flatten_after.png"), draw_regular_grid(flat))
	cv2.imwrite(str(ASSETS / "curved_photo.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

	# photos for the in-browser demos, with the hand-marked and the detected corners
	photos = {}
	for name in ["puzzle01", "puzzle01_rot-20"]:
		path = PHOTOS_DIR / f"{name}.jpeg"
		found, _ = find_grid(load_photo(path))
		photos[name] = {"src": data_url(path), "corners": order_corners(load_corners(name)).round(1).tolist(),
						"found": order_corners(found).round(1).tolist()}
	(ASSETS / "demo_photos.js").write_text("window.DEMO_PHOTOS = " + json.dumps(photos) + ";\n")

	video = RESULTS_DIR / "demo_video.mp4"
	if video.exists() and shutil.which("ffmpeg"):
		subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-c:v", "libx264", "-preset", "slow",
						"-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ASSETS / "demo.mp4")],
					   check=True)
	print("assets ready in", ASSETS)


if __name__ == "__main__":
	main()
