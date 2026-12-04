# Stress-test photos: renders new, different sudoku puzzles as printed pages and "photographs" them with
# a simulated phone camera (perspective tilt, rotation, uneven light, shadow, blur, noise, JPEG, page bend).
# These are NOT collected data and are never used for training; they only measure how the pipeline copes
# with many different puzzles, fonts and viewing conditions. Every photo has exact ground truth
# (givens and the four grid corners), saved next to it.
#
#   python synth_photos.py            -> data/synthetic_photos/  (stress set, 60 photos)

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from solver import count_solutions
from utils import DATA_DIR

OUT_DIR = DATA_DIR / "synthetic_photos"
# Fonts that are NOT among the 20 training/validation fonts, so the digits are a new font for the classifier.
# Windows fonts when available, otherwise the Hershey fonts of OpenCV are not used (they are training fonts).
TEST_FONT_CANDIDATES = ["verdana.ttf", "georgia.ttf", "tahoma.ttf", "calibri.ttf", "cambria.ttc", "segoeui.ttf",
						"trebuc.ttf", "arial.ttf", "times.ttf", "consola.ttf", "corbel.ttf", "candara.ttf"]
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]


def test_fonts():
	found = []
	for name in TEST_FONT_CANDIDATES:
		for d in FONT_DIRS:
			if (d / name).exists():
				found.append(d / name)
				break
	if not found:  # fall back to the bundled fonts (then the font is not new to the classifier)
		found = sorted((DATA_DIR / "fonts").glob("*.[ot]tf"))
	return found


def random_solution(rng):
	"""A random complete sudoku: shuffle a valid pattern by digits, rows within bands, bands, columns, stacks."""
	base = np.array([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)])
	digits = rng.permutation(9) + 1
	grid = digits[base - 1]
	rows = np.concatenate([rng.permutation(3) + 3 * b for b in rng.permutation(3)])
	cols = np.concatenate([rng.permutation(3) + 3 * s for s in rng.permutation(3)])
	grid = grid[rows][:, cols]
	return grid.T if rng.random() < 0.5 else grid


def make_puzzle(rng, givens=(26, 34)):
	"""Remove digits from a random solution while the puzzle keeps exactly one solution."""
	solution = random_solution(rng)
	puzzle = solution.copy()
	target = int(rng.integers(*givens))
	for idx in rng.permutation(81):
		if np.count_nonzero(puzzle) <= target:
			break
		r, c = divmod(int(idx), 9)
		keep = puzzle[r, c]
		puzzle[r, c] = 0
		if count_solutions(puzzle) != 1:
			puzzle[r, c] = keep
	return puzzle, solution


def render_page(puzzle, font_path, rng, grid_px=900, margin=260):
	"""A printed page: the grid in the middle, some 'newspaper' text blocks around it. Returns the page and the
	four outer grid corners (TL, TR, BR, BL) in page pixels."""
	size = grid_px + 2 * margin
	paper = int(rng.integers(225, 252))
	page = Image.new("L", (size, size), paper)
	draw = ImageDraw.Draw(page)
	ink = int(rng.integers(0, 50))
	x0 = y0 = margin
	step = grid_px / 9
	thin, thick = int(rng.integers(2, 4)), int(rng.integers(6, 10))
	for i in range(10):
		w = thick if i % 3 == 0 else thin
		p = x0 + i * step
		draw.line([(p, y0 - thick / 2), (p, y0 + grid_px + thick / 2)], fill=ink, width=w)
		draw.line([(x0 - thick / 2, p), (x0 + grid_px + thick / 2, p)], fill=ink, width=w)
	font = ImageFont.truetype(str(font_path), int(step * rng.uniform(0.55, 0.72)))
	for r in range(9):
		for c in range(9):
			if puzzle[r, c]:
				cx, cy = x0 + (c + 0.5) * step, y0 + (r + 0.5) * step
				draw.text((cx, cy), str(puzzle[r, c]), fill=ink, font=font, anchor="mm")
	# text-like clutter around the grid (title and paragraph lines)
	small = ImageFont.truetype(str(font_path), 34)
	draw.text((x0, 70), "SUDOKU  No. %d" % rng.integers(100, 999), fill=ink, font=ImageFont.truetype(str(font_path), 70))
	for k in range(int(rng.integers(3, 7))):
		y = y0 + grid_px + 60 + k * 45
		if y > size - 30:
			break
		draw.text((x0, y), "".join(rng.choice(list("abcdefghij klmnopq rstuvwxyz"), int(rng.integers(30, 50)))),
				  fill=ink, font=small)
	corners = np.array([[x0, y0], [x0 + grid_px, y0], [x0 + grid_px, y0 + grid_px], [x0, y0 + grid_px]], np.float32)
	return np.array(page), corners


def bend_page(page, corners, amount):
	"""Bend the page like a curled sheet: each column is shifted vertically by a smooth curve.
	Returns the bent page and the moved corners."""
	if amount == 0:
		return page, corners
	h, w = page.shape
	xs = np.arange(w, dtype=np.float32)
	shift = amount * np.sin(np.pi * xs / w) ** 2            # 0 at the sides, `amount` px in the middle
	map_x = np.tile(xs, (h, 1))
	map_y = np.arange(h, dtype=np.float32)[:, None] - shift[None, :] * (np.arange(h)[:, None] / h)
	bent = cv2.remap(page, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR, borderValue=int(page[0, 0]))
	moved = corners.copy()
	for p in moved:  # output y samples source y - shift(x) * y / h, so a source point moves to y / (1 - shift / h)
		p[1] = p[1] / (1 - amount * np.sin(np.pi * p[0] / w) ** 2 / h)
	return bent, moved


def photograph(page, corners, rng, out_size=(1600, 1200), tilt=0.0, rotation=0.0, light=0.0, blur=0.0,
			   noise=4.0, jpeg=85):
	"""Simulated phone photo of the page: perspective (tilt in degrees), in-plane rotation, background,
	uneven light (0 = even, 1 = strong gradient + shadow), blur, sensor noise and JPEG compression."""
	W, H = out_size
	h, w = page.shape
	src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
	# page size in the photo, then tilt: the far edge becomes shorter (one-point perspective)
	scale = rng.uniform(0.62, 0.8) * min(W, H) / max(w, h)
	pw, ph = w * scale, h * scale
	t = np.tan(np.radians(tilt)) * 0.55
	side = rng.choice([0, 1, 2, 3])
	quad = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], np.float32)
	shrink = {0: [0, 1], 1: [1, 2], 2: [2, 3], 3: [3, 0]}[side]   # which edge is far from the camera
	for i in shrink:
		j = [k for k in shrink if k != i][0]
		quad[i] = quad[i] + (quad[j] - quad[i]) * t * 0.5
	c, s = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
	quad = quad @ np.array([[c, s], [-s, c]], np.float32)
	quad += np.array([W / 2 + rng.uniform(-0.06, 0.06) * W, H / 2 + rng.uniform(-0.06, 0.06) * H], np.float32)
	M = cv2.getPerspectiveTransform(src, quad.astype(np.float32))

	bg = np.full((H, W), int(rng.integers(60, 160)), np.uint8)
	bg = cv2.GaussianBlur((bg + rng.normal(0, 18, (H, W))).clip(0, 255).astype(np.uint8), (0, 0), 9)
	mask = cv2.warpPerspective(np.full_like(page, 255), M, (W, H))
	photo = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_AREA)
	img = np.where(mask > 128, photo, bg).astype(np.float32)

	# uneven light: a linear gradient plus a soft round shadow
	yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
	ang = rng.uniform(0, 2 * np.pi)
	grad = ((xx - W / 2) * np.cos(ang) + (yy - H / 2) * np.sin(ang)) / max(W, H)
	gain = 1.0 + light * 0.9 * grad
	cx, cy, rad = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.25, 0.5) * max(W, H)
	shadow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2))
	gain *= 1.0 - light * 0.45 * shadow
	img = img * gain
	img = 255 * (img / 255) ** rng.uniform(0.85, 1.2)          # tone curve of the camera
	if blur > 0:
		img = cv2.GaussianBlur(img, (0, 0), blur)
	img = img + rng.normal(0, noise, img.shape)
	gray = img.clip(0, 255).astype(np.uint8)
	# slight colour cast so the photo is BGR like a real one
	tint = np.array([rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.0), 1.0])
	bgr = (gray[..., None] * tint).clip(0, 255).astype(np.uint8)
	ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
	photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)
	pts = cv2.perspectiveTransform(corners[None], M)[0]
	return photo, pts


CONDITIONS = {
	# name: (count, parameter ranges) - each photo draws its own values inside the ranges
	"easy":   (15, dict(tilt=(0, 10), rotation=(-8, 8), light=(0.0, 0.2), blur=(0.0, 0.6), bend=(0, 0))),
	"tilted": (15, dict(tilt=(20, 40), rotation=(-25, 25), light=(0.1, 0.4), blur=(0.0, 0.8), bend=(0, 0))),
	"light":  (15, dict(tilt=(0, 15), rotation=(-10, 10), light=(0.7, 1.0), blur=(0.3, 1.2), bend=(0, 0))),
	"curved": (15, dict(tilt=(0, 15), rotation=(-10, 10), light=(0.1, 0.4), blur=(0.0, 0.8), bend=(25, 60))),
}


def make_set(out_dir=OUT_DIR, seed=2026):
	rng = np.random.default_rng(seed)
	fonts = test_fonts()
	out_dir.mkdir(parents=True, exist_ok=True)
	meta = []
	k = 0
	for cond, (count, ranges) in CONDITIONS.items():
		for _ in range(count):
			k += 1
			puzzle, solution = make_puzzle(rng)
			font = fonts[k % len(fonts)]
			page, corners = render_page(puzzle, font, rng)
			p = {name: float(rng.uniform(*r)) for name, r in ranges.items()}
			page, corners = bend_page(page, corners, p["bend"])
			photo, pts = photograph(page, corners, rng, tilt=p["tilt"], rotation=p["rotation"], light=p["light"],
									blur=p["blur"], jpeg=int(rng.integers(55, 92)))
			name = f"synth{k:02d}_{cond}"
			cv2.imwrite(str(out_dir / f"{name}.jpeg"), photo)
			(out_dir / f"{name}.txt").write_text("\n".join("".join(map(str, row)) for row in puzzle) + "\n")
			np.savetxt(out_dir / f"{name}_corners.txt", pts, fmt="%.2f")
			meta.append(dict(name=name, condition=cond, font=font.stem, givens=int(np.count_nonzero(puzzle)),
							 solution="".join(map(str, solution.ravel())), **{key: round(v, 2) for key, v in p.items()}))
	(out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
	print(f"{len(meta)} photos in {out_dir} (fonts: {', '.join(sorted({m['font'] for m in meta}))})")
	return meta


if __name__ == "__main__":
	make_set()
