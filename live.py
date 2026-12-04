# Stretch goal: live video mode. Every frame: find the grid (step 2). When the four corners have stayed still
# for a few frames, the puzzle is read and solved once (steps 3-6); after that the solution is drawn on every
# new frame with that frame's own homography, so the digits stick to the page while the phone moves
# (augmented reality). If the grid is lost for a while, the next grid is treated as a new puzzle.
#
#   python live.py                    # webcam 0, press q to quit
#   python live.py video.mp4 out.mp4  # a video file in, the annotated video out

import sys
import time

import cv2
import numpy as np

from grid import find_grid
from reader import draw_solution, load_model, read_puzzle, solve_with_retries
from warp import warp_grid

STILL_PX = 6          # corners moving less than this (in pixels) count as still
STILL_FRAMES = 4      # read the puzzle after this many still frames
LOST_FRAMES = 15      # forget the puzzle after this many frames without a grid


class LiveSolver:
	def __init__(self, model):
		self.model = model
		self.prev = None
		self.still = 0
		self.lost = 0
		self.solution = None      # (result, givens, solved) of the current puzzle
		self.smooth = None

	def step(self, frame):
		"""Returns the annotated frame and a short status text."""
		corners, _ = find_grid(frame)
		out = frame.copy()
		if corners is None:
			self.lost += 1
			self.still = 0
			if self.lost > LOST_FRAMES:
				self.solution, self.prev, self.smooth = None, None, None
			return out, "searching for a grid"
		self.lost = 0
		move = np.inf if self.prev is None else np.abs(corners - self.prev).max()
		self.prev = corners
		self.still = self.still + 1 if move < STILL_PX else 0
		# light smoothing of the corners against jitter (not when the phone moves fast)
		self.smooth = corners if self.smooth is None or move > 20 else 0.6 * corners + 0.4 * self.smooth
		cv2.polylines(out, [self.smooth.astype(np.int32)], True, (0, 200, 255), 2, cv2.LINE_AA)

		if self.solution is None and self.still >= STILL_FRAMES:
			result = read_puzzle(frame, self.model, use_flatten=False)
			if result is not None:
				givens, solved, _ = solve_with_retries(result["grid"], result["probs"])
				if solved is not None:
					self.solution = (result, givens, solved)
		if self.solution is None:
			return out, "grid found - hold still to read" if self.still < STILL_FRAMES else "reading..."
		result, givens, solved = self.solution
		_, _, H_inv = warp_grid(frame, self.smooth)
		overlay = dict(result, H_inv=H_inv, mesh=None)
		return draw_solution(out, overlay, givens, solved), "solved"


def label(img, text, sub=""):
	cv2.rectangle(img, (0, 0), (img.shape[1], 44), (30, 30, 30), -1)
	cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
	if sub:
		cv2.putText(img, sub, (img.shape[1] - 12 - 11 * len(sub), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1,
					cv2.LINE_AA)
	return img


def run_stream(source, out_path=None, show=True):
	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		raise SystemExit(f"cannot open {source}")
	solver = LiveSolver(load_model())
	writer = None
	n, t0 = 0, time.perf_counter()
	while True:
		ok, frame = cap.read()
		if not ok:
			break
		out, status = solver.step(frame)
		n += 1
		fps = n / (time.perf_counter() - t0)
		label(out, f"live mode: {status}", f"{fps:.0f} fps")
		if out_path:
			if writer is None:
				writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
										 cap.get(cv2.CAP_PROP_FPS) or 25, (out.shape[1], out.shape[0]))
			writer.write(out)
		if show:
			cv2.imshow("Photo Sudoku Reader - live", out)
			if cv2.waitKey(1) & 0xFF == ord("q"):
				break
	cap.release()
	if writer is not None:
		writer.release()
	if show:
		cv2.destroyAllWindows()
	return n, n / max(time.perf_counter() - t0, 1e-9)


if __name__ == "__main__":
	src = sys.argv[1] if len(sys.argv) > 1 else 0
	src = int(src) if isinstance(src, str) and src.isdigit() else src
	out = sys.argv[2] if len(sys.argv) > 2 else None
	frames, fps = run_stream(src, out, show=out is None)
	print(f"{frames} frames, {fps:.1f} fps")
