# Evaluates the full pipeline on the synthetic stress-test photos (synth_photos.py): 60 different puzzles in
# 12 fonts the classifiers never saw, under four conditions (easy, tilted, uneven light, curved page).
# Reports the same numbers as evaluate.py - grid detection rate, empty/filled accuracy, digit accuracy and
# confusion matrix for each classifier, puzzles solved end to end - per condition.
#
#   python stress_test.py                -> results/stress_test.txt, results/stress_*.png

import json
import pickle
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from cells import binarize_grid, process_cells
from classify import MODELS_PATH
from flatten import flatten
from grid import find_grid, order_corners
from reader import load_model, run
from synth_photos import OUT_DIR, make_set
from utils import RESULTS_DIR, load_photo
from warp import split_cells, warp_grid

TOLERANCE = 0.25


def load_set():
	if not (OUT_DIR / "meta.json").exists():
		make_set()
	meta = json.loads((OUT_DIR / "meta.json").read_text())
	for m in meta:
		m["path"] = OUT_DIR / f"{m['name']}.jpeg"
		m["truth"] = np.array([[int(ch) for ch in line.strip()] for line in
							   (OUT_DIR / f"{m['name']}.txt").read_text().split()])
		m["corners"] = np.loadtxt(OUT_DIR / f"{m['name']}_corners.txt").astype(np.float32)
		m["solution_grid"] = np.array([int(ch) for ch in m["solution"]]).reshape(9, 9)
	return meta


def corner_error(found, true):
	if found is None:
		return np.inf
	found = order_corners(found)
	true = order_corners(true)
	cell = np.linalg.norm(true[1] - true[0]) / 9
	return min(np.linalg.norm(np.roll(found, k, axis=0) - true, axis=1).max() for k in range(4)) / cell


def evaluate(meta, models, reader_model):
	rows = []
	X, y, cond_of = [], [], []
	for m in meta:
		img = load_photo(m["path"])
		t0 = time.perf_counter()
		corners, method = find_grid(img)
		err = corner_error(corners, m["corners"])
		row = dict(name=m["name"], condition=m["condition"], grid_ok=bool(err < TOLERANCE), corner_error=float(err),
				   method=method)
		if corners is not None:
			_, H, _ = warp_grid(img, order_corners(corners))
			warped, _ = flatten(img, H)
			digits = process_cells(split_cells(binarize_grid(warped)))
			truth = m["truth"].ravel()
			row["empty_acc"] = float(np.mean([(d is None) == (t == 0) for d, t in zip(digits, truth)]))
			if row["grid_ok"]:
				for d, t in zip(digits, truth):
					if d is not None and t != 0:
						X.append(d.ravel() / 255.0); y.append(t); cond_of.append(m["condition"])
		result, drawn = run(m["path"], reader_model)
		row["seconds"] = time.perf_counter() - t0
		plain, _ = run(m["path"], reader_model, use_flatten=False)
		row["solved_without_flatten"] = bool(plain is not None and plain.get("solved") is not None
											 and np.array_equal(plain["solved"], m["solution_grid"]))
		row["solved"] = bool(result is not None and result.get("solved") is not None
							 and np.array_equal(result["solved"], m["solution_grid"]))
		if result is not None:
			row["digits_wrong"] = int(np.sum(result["grid"] != m["truth"]))
			row["orientation"] = result["orientation"]
		rows.append(row)
		if drawn is not None and m["name"] in ("synth01_easy", "synth20_tilted", "synth35_light", "synth50_curved"):
			cv2.imwrite(str(RESULTS_DIR / f"stress_solved_{m['name']}.jpg"), drawn)
	X, y, cond_of = np.array(X), np.array(y), np.array(cond_of)
	acc = {}
	cms = {}
	for name, model in models.items():
		pred = model.predict(X)
		acc[name] = {"all": float(np.mean(pred == y))}
		for c in sorted(set(cond_of)):
			acc[name][c] = float(np.mean(pred[cond_of == c] == y[cond_of == c]))
		cms[name] = confusion_matrix(y, pred, labels=list(range(1, 10)))
	return rows, acc, cms, len(y)


def report(rows, acc, cms, n_digits):
	conds = ["easy", "tilted", "light", "curved"]
	lines = [f"Stress test: {len(rows)} synthetic photos of {len(rows)} different puzzles, 12 unseen fonts",
			 f"(detected = every corner within {TOLERANCE} cell; digits = {n_digits} printed digits on correctly found grids)", ""]
	head = f"  {'':26s}" + "".join(f"{c:>9s}" for c in conds) + f"{'all':>9s}"
	lines.append(head)

	def line(label, values):
		return f"  {label:26s}" + "".join(f"{v:>9s}" for v in values)

	def per(cond_fn):
		out = []
		for c in conds + ["all"]:
			sel = [r for r in rows if c == "all" or r["condition"] == c]
			out.append(cond_fn(sel))
		return out

	lines.append(line("grid detected", per(lambda s: f"{sum(r['grid_ok'] for r in s)}/{len(s)}")))
	lines.append(line("mean corner error (cells)", per(lambda s: f"{np.mean([r['corner_error'] for r in s if np.isfinite(r['corner_error'])]):.2f}")))
	lines.append(line("empty/filled accuracy", per(lambda s: f"{np.mean([r.get('empty_acc', 0) for r in s]):.3f}")))
	for name, a in acc.items():
		lines.append(line(f"digits: {name}", [f"{a.get(c, float('nan')):.3f}" for c in conds] + [f"{a['all']:.3f}"]))
	lines.append(line("solved, homography only", per(lambda s: f"{sum(r['solved_without_flatten'] for r in s)}/{len(s)}")))
	lines.append(line("puzzles solved end to end", per(lambda s: f"{sum(r['solved'] for r in s)}/{len(s)}")))
	lines.append(line("mean seconds per photo", per(lambda s: f"{np.mean([r['seconds'] for r in s]):.2f}")))
	lines.append("")
	lines.append("Photos not solved:")
	for r in rows:
		if not r["solved"]:
			lines.append(f"  {r['name']}: grid {'ok' if r['grid_ok'] else 'MISSED'} (error {r['corner_error']:.2f}, "
						 f"{r['method']}), digits wrong {r.get('digits_wrong', '-')}")
	return "\n".join(lines)


def plot(rows, acc, cms):
	fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
	conds = ["easy", "tilted", "light", "curved"]
	x = np.arange(len(conds))
	for i, (name, a) in enumerate(acc.items()):
		ax[0].bar(x + (i - 2.5) * 0.13, [a[c] for c in conds], 0.13, label=name)
	ax[0].set_xticks(x, conds); ax[0].set_ylim(0.8, 1.0); ax[0].set_ylabel("digit accuracy")
	ax[0].set_title("Digit accuracy per classifier and condition"); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.3, axis="y")
	det = [np.mean([r["grid_ok"] for r in rows if r["condition"] == c]) for c in conds]
	sol = [np.mean([r["solved"] for r in rows if r["condition"] == c]) for c in conds]
	ax[1].bar(x - 0.2, det, 0.4, label="grid detected"); ax[1].bar(x + 0.2, sol, 0.4, label="solved end to end")
	ax[1].set_xticks(x, conds); ax[1].set_ylim(0, 1.05); ax[1].set_title("Grid detection and end-to-end solves")
	ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")
	best = max(acc, key=lambda k: acc[k]["all"])
	cm = cms[best]
	ax[2].imshow(cm, cmap="Blues")
	for i in range(9):
		for j in range(9):
			if cm[i, j]:
				ax[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
						   color="white" if cm[i, j] > cm.max() / 2 else "black")
	ax[2].set_xticks(range(9), range(1, 10)); ax[2].set_yticks(range(9), range(1, 10))
	ax[2].set_xlabel("predicted"); ax[2].set_ylabel("true"); ax[2].set_title(f"Confusion matrix, {best}")
	fig.tight_layout()
	fig.savefig(RESULTS_DIR / "stress_results.png", dpi=150, bbox_inches="tight")
	plt.close(fig)


if __name__ == "__main__":
	RESULTS_DIR.mkdir(exist_ok=True)
	with open(MODELS_PATH, "rb") as f:
		models = pickle.load(f)["models"]
	meta = load_set()
	rows, acc, cms, n = evaluate(meta, models, load_model())
	text = report(rows, acc, cms, n)
	print(text)
	(RESULTS_DIR / "stress_test.txt").write_text(text + "\n")
	(RESULTS_DIR / "stress_rows.json").write_text(json.dumps(rows, indent=1, default=str))
	plot(rows, acc, cms)
	print("saved results/stress_test.txt and results/stress_results.png")
