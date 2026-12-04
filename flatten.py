# Stretch goal: curved pages. After the homography the four outer corners are right, but on a curled page the
# grid lines between them bend, so cells near the curl are cut in the wrong place (and the bent outer edge can
# even leave the 450x450 square). Here we warp with a margin around the square, follow each of the 10
# horizontal and 10 vertical grid lines (morphological opening keeps the line pieces, then the strongest row or
# column in a band around the expected position, fitted with a smooth polynomial), intersect them into a
# 10x10 mesh, and remap every cell from its own four corners (piecewise bilinear) onto a regular 50 px grid.
# If too few lines can be followed, or the page is already flat, the plain homography is kept.

import cv2
import numpy as np

from preprocess import threshold_photo

SIZE = 450
STEP = SIZE / 9
PAD = 30


def line_masks(binary, length=21):
	horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
	vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
	return horizontal, vertical


def follow_line(mask, expected, band=18, strip=15):
	"""Positions of one line along the image: for each strip, the row with the most line pixels within
	+-band of the expected row. The line must run along axis 1 of mask (pass mask.T for vertical lines)."""
	n = mask.shape[1]
	xs, ys = [], []
	for x0 in range(PAD, PAD + SIZE - strip + 1, strip):
		lo, hi = int(max(expected - band, 0)), int(min(expected + band, mask.shape[0] - 1))
		profile = mask[lo:hi + 1, x0:x0 + strip].sum(axis=1).astype(float)
		if profile.max() < 255 * strip * 0.5:      # less than half the strip is line: no reliable point
			continue
		peak = np.flatnonzero(profile >= profile.max() * 0.8)
		ys.append(lo + peak.mean())
		xs.append(x0 + strip / 2)
	return np.array(xs), np.array(ys)


def fit_line(xs, ys, expected, degree=2):
	"""Robust polynomial y(x): fit, drop points more than 3 px off, fit again."""
	if len(xs) < 8:
		return None
	coef = np.polyfit(xs, ys, degree)
	keep = np.abs(np.polyval(coef, xs) - ys) < 3
	if keep.sum() < 8:
		return None
	coef = np.polyfit(xs[keep], ys[keep], degree)
	curve = np.polyval(coef, np.arange(PAD, PAD + SIZE))
	if np.abs(curve - expected).max() > STEP * 0.45:   # bent by almost half a cell: not this grid line
		return None
	return coef


def grid_mesh(binary):
	"""10x10 mesh of grid-line intersections in the padded warp, and how many of the 20 lines were followed."""
	horizontal, vertical = line_masks(binary)
	rows, cols = [], []
	for i in range(10):
		expected = PAD + i * STEP
		rows.append(fit_line(*follow_line(horizontal, expected), expected))
		cols.append(fit_line(*follow_line(vertical.T, expected), expected))
	found = sum(c is not None for c in rows) + sum(c is not None for c in cols)
	for i in range(10):                               # a line that was not followed stays straight
		if rows[i] is None:
			rows[i] = np.array([0.0, 0.0, PAD + i * STEP])
		if cols[i] is None:
			cols[i] = np.array([0.0, 0.0, PAD + i * STEP])
	mesh = np.zeros((10, 10, 2), np.float32)
	for i in range(10):
		for j in range(10):
			x = PAD + j * STEP
			for _ in range(5):                        # intersect y = row_i(x) and x = col_j(y)
				y = np.polyval(rows[i], x)
				x = np.polyval(cols[j], y)
			mesh[i, j] = (x, y)
	return mesh, found


def regular_mesh():
	g = np.stack(np.meshgrid(np.arange(10) * STEP, np.arange(10) * STEP), axis=-1)
	return (g + PAD).astype(np.float32)


def remap_from_mesh(img, mesh):
	"""Piecewise bilinear map: output pixel (u, v) in cell (i, j) comes from the cell's four mesh corners."""
	v, u = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
	j = np.minimum((u / STEP).astype(int), 8)
	i = np.minimum((v / STEP).astype(int), 8)
	s = (u / STEP - j)[..., None]
	t = (v / STEP - i)[..., None]
	src = ((1 - s) * (1 - t) * mesh[i, j] + s * (1 - t) * mesh[i, j + 1] +
		   (1 - s) * t * mesh[i + 1, j] + s * t * mesh[i + 1, j + 1]).astype(np.float32)
	return cv2.remap(img, np.ascontiguousarray(src[..., 0]), np.ascontiguousarray(src[..., 1]),
					 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def flatten(img, H, min_lines=12):
	"""img: the original photo, H: its homography to the 450x450 square. Returns the flattened 450x450 grid and
	the mesh in padded-warp coordinates (None when the plain homography is kept)."""
	T = np.array([[1, 0, PAD], [0, 1, PAD], [0, 0, 1]], np.float64) @ H
	padded = cv2.warpPerspective(img, T, (SIZE + 2 * PAD, SIZE + 2 * PAD), flags=cv2.INTER_LINEAR,
								 borderMode=cv2.BORDER_REPLICATE)
	mesh, found = grid_mesh(threshold_photo(padded))
	plain = padded[PAD:PAD + SIZE, PAD:PAD + SIZE]
	if found < min_lines or np.abs(mesh - regular_mesh()).max() < 2.0:   # too few lines, or already flat
		return plain.copy(), None
	return remap_from_mesh(padded, mesh), mesh


def mesh_point(mesh, u, v):
	"""Where a point of the regular (flattened) 450x450 grid lies in the plain homography warp."""
	if mesh is None:
		return np.array([u, v], np.float32)
	j, i = min(int(u / STEP), 8), min(int(v / STEP), 8)
	s, t = u / STEP - j, v / STEP - i
	p = ((1 - s) * (1 - t) * mesh[i, j] + s * (1 - t) * mesh[i, j + 1] +
		 (1 - s) * t * mesh[i + 1, j] + s * t * mesh[i + 1, j + 1])
	return (p - PAD).astype(np.float32)


def draw_regular_grid(img, color=(0, 0, 255), offset=0):
	out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
	for k in range(10):
		p = int(round(offset + k * STEP))
		cv2.line(out, (offset, p), (offset + SIZE, p), color, 1, cv2.LINE_AA)
		cv2.line(out, (p, offset), (p, offset + SIZE), color, 1, cv2.LINE_AA)
	return out


if __name__ == "__main__":
	# figure for the report: a curved synthetic photo that is only solved with flattening
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	from grid import find_grid, order_corners
	from synth_photos import OUT_DIR
	from utils import RESULTS_DIR, load_photo, to_rgb
	from warp import warp_grid

	img = load_photo(OUT_DIR / "synth50_curved.jpeg")
	corners, _ = find_grid(img)
	_, H, _ = warp_grid(img, order_corners(corners))
	T = np.array([[1, 0, PAD], [0, 1, PAD], [0, 0, 1]], np.float64) @ H
	padded = cv2.warpPerspective(img, T, (SIZE + 2 * PAD, SIZE + 2 * PAD), borderMode=cv2.BORDER_REPLICATE)
	mesh, found = grid_mesh(threshold_photo(padded))
	followed = padded.copy()
	for i in range(10):
		cv2.polylines(followed, [mesh[i].astype(np.int32)], False, (0, 170, 0), 2, cv2.LINE_AA)
		cv2.polylines(followed, [mesh[:, i].astype(np.int32)], False, (0, 170, 0), 2, cv2.LINE_AA)
	flat, _ = flatten(img, H)
	shown = img.copy()
	cv2.polylines(shown, [order_corners(corners).astype(np.int32)], True, (0, 0, 255), 4)
	panels = [(shown, "curved page (synthetic), corners found"),
			  (draw_regular_grid(padded[PAD:PAD + SIZE, PAD:PAD + SIZE]), "homography only: lines leave the cells"),
			  (followed, f"followed grid lines ({found}/20) -> 10x10 mesh"),
			  (draw_regular_grid(flat), "flattened: every cell on the regular grid")]
	fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
	for ax, (im, title) in zip(axes, panels):
		ax.imshow(to_rgb(im)); ax.set_title(title, fontsize=11); ax.axis("off")
	fig.tight_layout()
	RESULTS_DIR.mkdir(exist_ok=True)
	fig.savefig(RESULTS_DIR / "flatten_example.png", dpi=130, bbox_inches="tight")
	print(f"followed {found}/20 lines, max mesh shift {np.abs(mesh - regular_mesh()).max():.1f} px; saved results/flatten_example.png")
