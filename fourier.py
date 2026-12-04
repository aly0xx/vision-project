# Stretch goal: estimate the cell size (and the grid's rotation) from the peaks of the image's Fourier spectrum,
# without using the detected corners. Grid lines repeat every cell, so the thresholded photo has strong
# frequency peaks at multiples of 1 / cell size in the two line directions. We take the 2D FFT of the thresholded
# image (Hann window against edge effects), find the line direction from the strongest peak outside the low
# frequencies, and pick the cell frequency along that direction with a harmonic product S(f) S(2f) S(3f).
# Cell size = image size / frequency; rotation = peak angle.
#
#   python fourier.py   -> results/fourier_cell_size.png, results/fourier.txt

import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from augment import load_corners
from grid import working_copy
from preprocess import threshold_photo
from utils import PHOTOS_DIR, RESULTS_DIR, load_photo


def spectrum(binary):
	n = max(binary.shape)
	img = np.zeros((n, n), np.float32)
	img[:binary.shape[0], :binary.shape[1]] = binary / 255.0
	img -= img.mean()
	win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
	F = np.fft.fftshift(np.abs(np.fft.fft2(img * win)))
	return F, n


def ray_profile(F, angle, radii):
	"""|F| along a ray from the centre (max over a small neighbourhood, to tolerate perspective spread)."""
	c = F.shape[0] // 2
	out = []
	for rho in radii:
		best = 0.0
		for da in np.radians([-3, -1.5, 0, 1.5, 3]):
			x, y = c + rho * np.cos(angle + da), c + rho * np.sin(angle + da)
			xi, yi = int(round(x)), int(round(y))
			if 1 <= xi < F.shape[1] - 1 and 1 <= yi < F.shape[0] - 1:
				best = max(best, F[yi - 1:yi + 2, xi - 1:xi + 2].max())
		out.append(best)
	return np.array(out)


def cell_size_from_spectrum(img, min_cell=6):
	"""Returns (cell size in pixels of img, grid angle in degrees, spectrum, peak position).
	1. 2D FFT of the thresholded photo; the strongest peak outside the low frequencies gives the line direction.
	2. Along that direction, every multiple of the cell frequency is a peak (all 10 lines are in phase there),
	   while the thick-line frequency (1/3) and the harmonics have gaps. A harmonic product
	   S(f) * S(2f) * S(3f) (as in pitch detection) is largest at the cell frequency."""
	small, scale = working_copy(img, 800)
	binary = threshold_photo(small)
	F, n = spectrum(binary)
	c = n // 2
	yy, xx = np.mgrid[0:n, 0:n] - c
	r = np.hypot(xx, yy)
	lo, hi = 8.5, n / min_cell / 3                 # a 9x9 grid has at least 9 cells across; 3 harmonics must fit
	band = (r >= lo) & (r <= 3 * hi) & (yy >= 0)
	py, px = np.unravel_index(np.argmax(np.where(band, F, 0)), F.shape)
	angle = np.arctan2(py - c, px - c)
	radii = np.arange(lo, hi, 0.25)
	S = ray_profile(F, angle, np.concatenate([radii, 2 * radii, 3 * radii])).reshape(3, -1)
	score = np.log(S + 1e-6).sum(axis=0)
	rho = radii[int(np.argmax(score))]
	cell = n / rho / scale
	deg = (np.degrees(angle) + 45) % 90 - 45       # line direction modulo 90 degrees
	return cell, deg, F, (c + rho * np.cos(angle), c + rho * np.sin(angle))


def true_cell(corners):
	c = np.array(corners, np.float32)
	sides = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]
	return np.mean(sides) / 9


def evaluate():
	rows = []
	for path in sorted(PHOTOS_DIR.glob("*.jpeg")):
		cell, angle, _, _ = cell_size_from_spectrum(load_photo(path))
		rows.append(("real", path.stem, float(cell), float(true_cell(load_corners(path.stem)))))
	synth_dir = PHOTOS_DIR.parent / "synthetic_photos"
	for path in sorted(synth_dir.glob("synth*.jpeg")):
		cell, angle, _, _ = cell_size_from_spectrum(load_photo(path))
		rows.append(("synthetic", path.stem, float(cell), float(true_cell(np.loadtxt(synth_dir / f"{path.stem}_corners.txt")))))
	return rows


def main():
	RESULTS_DIR.mkdir(exist_ok=True)
	rows = evaluate()
	lines = ["Cell size from the Fourier spectrum (no corners used) vs cell size from the true corners"]
	for group in ("real", "synthetic"):
		sel = [r for r in rows if r[0] == group]
		err = np.array([abs(r[2] - r[3]) / r[3] for r in sel])
		lines.append(f"  {group:9s} {len(sel):2d} photos: median error {np.median(err) * 100:.1f} %, "
					 f"within 10 %: {np.sum(err < 0.10)}/{len(sel)}, worst {err.max() * 100:.0f} % "
					 f"({sel[int(np.argmax(err))][1]})")
	text = "\n".join(lines)
	print(text)
	(RESULTS_DIR / "fourier.txt").write_text(text + "\n")
	(RESULTS_DIR / "fourier_rows.json").write_text(json.dumps(rows, indent=1))

	path = PHOTOS_DIR / "puzzle01_rot20.jpeg"
	img = load_photo(path)
	cell, angle, F, peak = cell_size_from_spectrum(img)
	fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
	ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[0].set_title(f"{path.stem}: cell {cell:.1f} px, angle {angle:.0f} deg")
	ax[0].axis("off")
	n = F.shape[0]; c = n // 2; z = min(n // 2, int(3.5 * np.hypot(peak[0] - c, peak[1] - c)))
	ax[1].imshow(np.log1p(F[c - z:c + z, c - z:c + z]), cmap="magma", extent=[-z, z, z, -z])
	ax[1].plot(peak[0] - c, peak[1] - c, "c+", ms=14, mew=2)
	ax[1].set_title("log |FFT| of the thresholded photo (centre)\n+ = cell frequency peak"); ax[1].set_xlabel("cycles per image")
	t = np.array([r[3] for r in rows]); e = np.array([r[2] for r in rows]); g = np.array([r[0] for r in rows])
	for name, mk in (("real", "o"), ("synthetic", "s")):
		ax[2].plot(t[g == name], e[g == name], mk, alpha=.7, label=name)
	lim = [0, max(t.max(), e.max()) * 1.1]
	ax[2].plot(lim, lim, "k--", lw=1); ax[2].set_xlim(lim); ax[2].set_ylim(lim)
	ax[2].set_xlabel("cell size from true corners (px)"); ax[2].set_ylabel("cell size from spectrum (px)")
	ax[2].set_title("Fourier estimate vs truth"); ax[2].legend(); ax[2].grid(alpha=.3)
	fig.tight_layout(); fig.savefig(RESULTS_DIR / "fourier_cell_size.png", dpi=150, bbox_inches="tight"); plt.close(fig)
	print("saved results/fourier_cell_size.png")


if __name__ == "__main__":
	main()
