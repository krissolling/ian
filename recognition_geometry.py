"""Construction cues measured on the ink, independently of font names or tags."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

SIDE = 64
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")


def _corner(m):
    """Follow the boundary between the two sides of a box corner.

    Classify only if both sides meet the ink. A chord is a chamfer, a
    bowed boundary is round, and a large jump is a step.
    """
    y, x = np.argmax(m[:, 1]), np.argmax(m[1])
    if not m[:, 1].any() or not m[1].any() or max(x, y) > 40:
        return "open"
    if x <= 2 and y <= 2:
        return "square"
    if min(x, y) < 4 or max(x, y) > 2.7 * min(x, y):
        return "tapered"
    curve = np.argmax(m[1 : y + 1], axis=1).astype(float)
    steps = np.abs(np.diff(curve))
    # Repeated long plateaus with large jumps are pixel stairs even when
    # no single jump spans more than half the corner.
    if steps.max() > max(4, 0.55 * x) or (
        steps.max() >= 5 and np.count_nonzero(steps) <= len(curve) // 4
    ):
        return "stepped"
    diff = curve - np.linspace(x, 1, len(curve))
    if np.mean(np.abs(diff)) <= max(1.1, 0.085 * x):
        return "chamfered"
    if diff.mean() < -0.09 * x:
        return "rounded"
    return "irregular"


def _end(m):
    """Inspect the outer ends of vertical strokes at the top of a normalized mask."""
    widths = m[[1, 3, 6, 10]].sum(1)
    if min(widths) < 3:
        return "narrow"
    # Only label features resembling a stem end, not the top of a bowl.
    center = m[10] & m[6]
    if not center.any() or (center & m[1]).sum() < 0.55 * center.sum():
        return "tapered"
    if widths[0] > 1.12 * widths[-1] and widths[1] > 1.025 * widths[-1]:
        return "flared"
    if abs(float(widths[1]) - widths[-1]) <= max(2, 0.1 * widths[-1]):
        return "flat"
    return "tapered"


def _inner(m):
    """Classify the end of a single central gap or the outline of a closed counter.
    Use only for dense masks. Reject branching or off-centre counters.
    """
    right = m[:, 32:]
    left = m[:, :32][:, ::-1]
    spans = left.argmax(axis=1) + right.argmax(axis=1)
    spans[~left.any(axis=1) | ~right.any(axis=1) | m[:, 32]] = 0
    nz = np.flatnonzero(spans)
    if len(nz) < 6 or np.max(np.diff(nz)) != 1:
        return "complex"
    widths = np.asarray(spans)[nz]
    if widths.max() < 5:
        return "complex"
    open_top = nz[0] <= 1
    open_bottom = nz[-1] >= SIDE - 2
    if open_top and open_bottom:
        return "complex"
    if open_top or open_bottom:
        if open_top:
            widths = widths[::-1]
        # Last scan before the slot ends, relative to the main channel.
        width = float(np.median(widths[len(widths) // 3 :]))
        if not width:
            return "complex"
        if widths[0] >= 0.84 * width:
            return "flat slot"
        if widths[0] < 0.4 * width and widths[max(1, len(widths) // 6)] < 0.7 * width:
            return "pointed slot"
        return "rounded slot"
    if widths.mean() > 0.92 * widths.max():
        return "rectangular counter"
    if widths.mean() < 0.63 * widths.max():
        return "tapered counter"
    return "round counter"


@dataclass
class Profile:
    corners: tuple
    ends: tuple
    patches: np.ndarray
    edges: np.ndarray
    density: float
    inner: str

    def labels(self):
        return dict(
            corners=dict(zip(CORNER_NAMES, self.corners)),
            ends=dict(zip(("top", "bottom"), self.ends)),
            interior=self.inner,
        )


def profile(ink):
    """Compute occupancy and outer corner contours at a fixed aspect-normalized scale."""
    gray = np.asarray(
        Image.fromarray(np.asarray(ink, dtype=np.float32)).resize(
            (SIDE, SIDE), Image.Resampling.BILINEAR
        )
    )
    m = gray >= 0.5
    turns = [m, m[:, ::-1], m[::-1, ::-1], m[::-1]]
    corners = tuple(_corner(t) for t in turns)
    ends = (_end(m), _end(m[::-1]))
    # In a 4 x 4 grid measure boundary direction with unsigned gradients.
    # This separates a diagonal edge from steps with similar total ink.
    dy, dx = np.gradient(gray)
    grad = np.stack((np.abs(dx), np.abs(dy), np.abs(dx + dy), np.abs(dx - dy)))
    patches = grad.reshape(4, 4, 16, 4, 16).sum((2, 4))
    traces = []
    for t in turns:
        for s in (t, t.T):
            a = s[:24]
            traces.append(np.minimum(27, np.where(a.any(1), a.argmax(1), 27)))
    return Profile(
        corners,
        ends,
        patches,
        np.array(traces, np.float32),
        float(gray.mean()),
        _inner(m) if gray.mean() > 0.60 else "unclassified",
    )


def agreement(a, b):
    gradient = 1 - float(np.abs(a.patches - b.patches).sum()) / max(
        float((a.patches + b.patches).sum()), 1e-6
    )
    contour = float(np.exp(-np.abs(a.edges - b.edges).mean() / 5))
    corners = sum(x == y for x, y in zip(a.corners, b.corners)) / 4
    ends = sum(x == y for x, y in zip(a.ends, b.ends)) / 2
    base = 0.38 * gradient + 0.32 * contour + 0.2 * corners + 0.1 * ends
    if a.density > 0.60:
        # When the body is almost solid, score the geometry of removed ink explicitly.
        if a.inner not in ("complex", "unclassified"):
            return 0.40 * base + 0.40 * corners + 0.20 * (a.inner == b.inner)
        return 0.55 * base + 0.45 * corners
    return base
