# Builds results/demo_video.mp4 (about 1.5 minutes, 1280x720): title, the pipeline steps on our photo, the live
# mode following a moving camera, the stress-test photos solved, and the evaluation numbers.
# The moving-camera clip is simulated (a new puzzle rendered and filmed by a virtual camera), so the video can be
# rebuilt anywhere; for the submission, also record the real phone with:  python live.py 0
#
#   python make_demo_video.py     (run main.py and stress_test.py first, for the figures)

import json

import cv2
import numpy as np

from live import LiveSolver, label
from reader import load_model, run
from synth_photos import OUT_DIR, make_puzzle, render_page, test_fonts
from utils import PHOTOS_DIR, RESULTS_DIR, load_photo

W, H, FPS = 1280, 720, 25


def fit(img, w=W, h=H - 120, bg=(250, 250, 250)):
	if img.ndim == 2:
		img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
	s = min(w / img.shape[1], h / img.shape[0])
	small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
	canvas = np.full((h, w, 3), bg, np.uint8)
	y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
	canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
	return canvas


def card(title, lines=(), sub=""):
	img = np.full((H, W, 3), (40, 30, 25), np.uint8)
	cv2.putText(img, title, (70, 200), cv2.FONT_HERSHEY_DUPLEX, 1.7, (255, 255, 255), 2, cv2.LINE_AA)
	if sub:
		cv2.putText(img, sub, (72, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 200, 255), 2, cv2.LINE_AA)
	for i, line in enumerate(lines):
		cv2.putText(img, line, (90, 330 + 48 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA)
	return img


def captioned(img, caption, step=""):
	frame = np.full((H, W, 3), (250, 250, 250), np.uint8)
	frame[60:H - 60] = fit(img)
	cv2.rectangle(frame, (0, 0), (W, 56), (40, 30, 25), -1)
	cv2.putText(frame, step, (20, 38), cv2.FONT_HERSHEY_DUPLEX, 0.95, (120, 200, 255), 2, cv2.LINE_AA)
	cv2.putText(frame, caption, (20 + 18 * len(step) + 20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
				cv2.LINE_AA)
	return frame


def camera_frame(page, t, total):
	"""A virtual hand-held phone: smooth tilt, rotation, zoom and drift, plus small shake and changing light."""
	h, w = page.shape
	phase = t / total
	moving = 0.0 if 0.25 < phase < 0.45 else 1.0          # holds still for a moment so the puzzle is read
	tilt = 12 + 14 * np.sin(2 * np.pi * phase * 1.3) * moving
	rot = 8 * np.sin(2 * np.pi * phase * 0.9 + 1) * moving + 3
	zoom = 0.78 + 0.08 * np.sin(2 * np.pi * phase * 0.7) * moving
	cx = W / 2 + 60 * np.sin(2 * np.pi * phase * 1.1) * moving
	cy = H / 2 + 25 * np.cos(2 * np.pi * phase * 0.8) * moving
	rng = np.random.default_rng(int(t))
	shake = rng.normal(0, 0.8 * moving + 0.3, 2)
	scale = zoom * H / h
	pw, ph = w * scale, h * scale
	q = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], np.float32)
	k = np.tan(np.radians(tilt)) * 0.25
	q[0, 0] += pw * k; q[1, 0] -= pw * k                    # top edge further away
	c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
	q = q @ np.array([[c, s], [-s, c]], np.float32) + np.array([cx, cy], np.float32) + shake.astype(np.float32)
	M = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), q)
	bg = np.full((H, W), 95, np.uint8)
	photo = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_AREA, borderValue=95)
	yy, xx = np.mgrid[0:H, 0:W]
	light = 1.0 - 0.25 * ((xx / W) * np.cos(phase * 6) + (yy / H) * np.sin(phase * 6) + 1) / 2
	img = (photo * light + rng.normal(0, 2.5, (H, W))).clip(0, 255).astype(np.uint8)
	return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def main():
	RESULTS_DIR.mkdir(exist_ok=True)
	out = cv2.VideoWriter(str(RESULTS_DIR / "demo_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

	def hold(img, seconds):
		for _ in range(int(seconds * FPS)):
			out.write(img)

	hold(card("Photo Sudoku Reader", ["CSCE 4603 Computer Vision - course project, option 1",
									  "Moaz Allam  -  Zeyad Maher  -  Aly Youssef",
									  "phone photo -> grid -> digits -> solve -> answer drawn back"],
			  "reads a printed sudoku from a photo and solves it"), 5)

	steps = [("step1_thresholds.png", "1 Threshold", "Gaussian blur + adaptive threshold (vs global and Otsu)"),
			 ("step2_grid.png", "2 Grid", "largest contour / Hough lines, Harris check, grid-line score"),
			 ("step3_warp.png", "3 Warp", "homography to a 450 x 450 top-down square, 81 cells"),
			 ("step4_lines_removed.png", "4 Cells", "line removal by opening, connected components"),
			 ("step4_digits.png", "4 Digits", "one 28 x 28 digit per filled cell"),
			 ("step5_training.png", "5 Classify", "KNN, SVM, MLP, with and without PCA"),
			 ("solved_puzzle01.png", "6 Solve", "backtracking, answer drawn with the inverse homography")]
	for name, step, caption in steps:
		path = RESULTS_DIR / name
		if path.exists():
			hold(captioned(cv2.imread(str(path)), caption, step), 4)

	# live mode on a moving virtual camera, with a new puzzle in a font the classifier never saw
	rng = np.random.default_rng(7)
	puzzle, _ = make_puzzle(rng)
	page, _ = render_page(puzzle, test_fonts()[0], rng)
	solver = LiveSolver(load_model())
	hold(card("Live mode", ["every frame: find the grid", "corners still for 4 frames: read and solve once",
							"then the answer follows the page with each frame's homography"], "stretch goal"), 3)
	total = 22 * FPS
	for t in range(total):
		frame = camera_frame(page, t, total)
		annotated, status = solver.step(frame)
		out.write(label(annotated, f"live mode: {status}", "new puzzle, unseen font"))

	# stress-test photos
	hold(card("Stress test", ["60 new puzzles, 12 fonts never used in training",
							  "easy / tilted 20-40 deg / uneven light / curved page",
							  "rendered and photographed by a simulated phone camera"], "how far does it generalise?"), 3)
	model = load_model()
	meta = json.loads((OUT_DIR / "meta.json").read_text())
	for m in [m for m in meta if m["name"].endswith(("_easy", "_tilted", "_light", "_curved"))][::5][:12]:
		result, drawn = run(OUT_DIR / f"{m['name']}.jpeg", model)
		img = drawn if drawn is not None else load_photo(OUT_DIR / f"{m['name']}.jpeg")
		hold(captioned(img, f"{m['condition']}: {m['font']} font, tilt {m['tilt']:.0f} deg, bend {m['bend']:.0f} px",
					   "Stress"), 2)

	stress = (RESULTS_DIR / "stress_test.txt").read_text().splitlines() if (RESULTS_DIR / "stress_test.txt").exists() else []
	solved = next((l.split()[-1] for l in stress if l.strip().startswith("puzzles solved")), "-")
	grids = next((l.split()[-1] for l in stress if l.strip().startswith("grid detected")), "-")
	hold(card("Results", ["our photos: grid 18/18, digits 576/576, solved 18/18",
						  f"stress test: grid {grids}, solved end to end {solved}",
						  "best digit classifier on new fonts: KNN (validation said SVM + PCA)",
						  "stretch goals: tilted + curved pages, Fourier cell size, live mode"], "evaluation"), 6)
	out.release()
	print("saved results/demo_video.mp4")


if __name__ == "__main__":
	main()
