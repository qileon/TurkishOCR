"""A second way to cut a hand-written page into lines. The app does not use it.

The app's cutter (own_reader.split_lines_valleys) works with one line spacing for the whole page. This one looks
for every line separately. It keeps touching lines apart better, but on the whole test pages the text came out
worse, so it stays here as an experiment.

It follows the classic methods from the handwriting segmentation contests (ICDAR 2009/2013):
1. take away printed grid and ruled lines (long thin straight strokes),
2. measure how tall the letters are, from the pieces of ink on the page,
3. find the text lines as peaks of ink, so the number of lines comes from the page itself,
4. between two lines, find the path from left to right that crosses the least ink (it can bend around
   the tails of g, y, ş and words squeezed in between),
5. cut out each line between its two paths and white out ink that belongs to the next line.
"""
import numpy as np
from PIL import Image
from scipy import ndimage, signal

WORK_W = 1600  # we look at the page at this width; the cut lines come from the full picture
PROMINENCE = 0.15  # how much a line must stand out in the ink count
WEAK = 0.3  # lines weaker than this share of the strong lines are stray marks


def ink_image(gray):
    """Ink close to 1, paper close to 0."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    return np.clip((hi - g) / max(hi - lo, 1.0), 0, 1)


def remove_rules(ink, h_len=100, v_len=100, strength=0.85):
    """Grid and ruled paper: long thin horizontal or vertical strokes. A grey opening with a long flat
    shape keeps only those, so we can take them away. Handwriting is never that long and straight."""
    horizontal = ndimage.grey_opening(ink, size=(1, h_len))
    vertical = ndimage.grey_opening(ink, size=(v_len, 1))
    return np.clip(ink - strength * np.maximum(horizontal, vertical), 0, 1)


def letter_height(mask):
    """The usual height of a piece of ink (a letter or a joined-up word), from the pieces on the page."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return 20.0
    boxes = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel())[1:]
    hs = []
    page_h = mask.shape[0]
    for box, area in zip(boxes, sizes):
        h = box[0].stop - box[0].start
        w = box[1].stop - box[1].start
        if area >= 40 and 10 <= h <= 0.25 * page_h and 0.1 <= w / h <= 8:  # 10 px at 1600 wide: smaller is dust or dots
            hs.append(h)
    if len(hs) < 5:
        return 20.0
    logs = np.log(hs)
    hist, edges = np.histogram(logs, bins=30)
    peak = np.exp((edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2)
    near = [h for h in hs if peak / 1.6 <= h <= peak * 1.6]
    return float(np.percentile(near, 40))  # a bit under the middle: joined-up words are taller than letters


def line_spacing(rows, h):
    """The usual distance between lines: the strongest repeat in the row counts, searched only between
    0.6 and 3 letter heights. The letter height tells us the scale, so a page with 3 big lines and a
    page with 30 small lines are both measured right."""
    centered = rows - rows.mean()
    auto = np.correlate(centered, centered, mode="full")[len(rows) - 1:]
    lo, hi = max(int(0.6 * h), 3), min(int(3 * h), len(rows) - 1)
    if hi <= lo:
        return 1.5 * h
    return float(lo + np.argmax(auto[lo:hi]))


def find_bands(ink, h):
    """Centres of the text lines: peaks of the ink count per row, at least about one line spacing apart."""
    rows = ink.sum(axis=1)
    spacing = line_spacing(ndimage.gaussian_filter1d(rows, max(0.15 * h, 1.0)), h)
    smooth = ndimage.gaussian_filter1d(rows, max(0.2 * spacing, 1.0))
    if smooth.max() <= 0:
        return []
    peaks, _ = signal.find_peaks(smooth, distance=max(int(0.6 * spacing), 2),
                                 prominence=PROMINENCE * np.percentile(smooth, 95))
    # drop very weak bands (stray marks), compared with the strong ones
    strong = np.percentile([smooth[p] for p in peaks], 75) if len(peaks) else 0
    return [int(p) for p in peaks if smooth[p] >= WEAK * strong]


def separator(ink, top, bottom, h):
    """The cheapest path from left to right between two line centres (dynamic programming).
    Crossing ink costs a lot, coming close to ink costs a little, leaving the middle costs a little."""
    band = ink[top:bottom]
    rows, cols = band.shape
    if rows < 3:
        return np.full(ink.shape[1], (top + bottom) // 2)
    near_ink = np.exp(-ndimage.distance_transform_edt(band < 0.3) / max(0.12 * h, 1.0))
    mid = (rows - 1) / 2
    off_mid = ((np.arange(rows) - mid) / max(rows, 1)) ** 2
    cost = 30 * band + 4 * near_ink + 2 * off_mid[:, None]
    total = cost[:, 0].copy()
    back = np.zeros((rows, cols), np.int8)
    moves = np.arange(-2, 3)
    for x in range(1, cols):
        options = np.full((5, rows), np.inf)
        for i, d in enumerate(moves):
            src = np.arange(rows) - d
            ok = (src >= 0) & (src < rows)
            options[i, ok] = total[src[ok]] + 0.3 * abs(d)
        best = options.argmin(axis=0)
        total = options[best, np.arange(rows)] + cost[:, x]
        back[:, x] = moves[best]
    path = np.zeros(cols, int)
    y = int(total.argmin())
    for x in range(cols - 1, -1, -1):
        path[x] = y
        y -= int(back[y, x])
        y = min(max(y, 0), rows - 1)
    return path + top


def split_lines(gray, return_debug=False):
    """gray: a cleaned, straightened page (paper white, ink dark). Returns the line pictures, top to bottom."""
    H, W = gray.shape
    scale = WORK_W / W
    small = np.asarray(Image.fromarray(gray).resize((WORK_W, max(int(H * scale), 1)), Image.LANCZOS))
    ink = ink_image(small)
    clean = remove_rules(ink)
    mask = clean > 0.35
    h = letter_height(mask)
    work = clean * mask
    # columns that are dark from top to bottom are page edges or margin rules, not text
    work[:, mask.mean(axis=0) > 0.5] = 0
    centres = find_bands(work, h)
    if not centres:
        return ([], {}) if return_debug else []
    seps = [np.zeros(WORK_W, int)]
    for a, b in zip(centres, centres[1:]):
        gap = b - a
        top, bottom = a + int(0.15 * gap), b - int(0.15 * gap) + 1
        seps.append(separator(work, top, bottom, h))
    seps.append(np.full(WORK_W, work.shape[0] - 1))
    crops = []
    for upper, lower in zip(seps, seps[1:]):
        y0, y1 = int(upper.min()), int(lower.max()) + 1
        region = work[y0:y1]
        inside = (np.arange(y0, y1)[:, None] >= upper[None, :]) & (np.arange(y0, y1)[:, None] <= lower[None, :])
        cols = np.where((region * inside).sum(axis=0) > 0.5)[0]
        if len(cols) < 3 or (region * inside).sum() < 2 * h:
            continue
        x0, x1 = max(cols.min() - int(0.3 * h), 0), min(cols.max() + int(0.3 * h), WORK_W - 1)
        # back to the full picture
        Y0, Y1 = int(y0 / scale), min(int(y1 / scale) + 1, H)
        X0, X1 = int(x0 / scale), min(int(x1 / scale) + 1, W)
        piece = gray[Y0:Y1, X0:X1].copy()
        # white out what lies above the upper path or below the lower path (it belongs to other lines)
        xs = np.clip((np.arange(X0, X1) * scale).astype(int), 0, WORK_W - 1)
        up = (upper[xs] / scale).astype(int) - Y0
        low = (lower[xs] / scale).astype(int) - Y0
        yy = np.arange(Y1 - Y0)[:, None]
        outside = (yy < up[None, :]) | (yy > low[None, :])
        piece[outside] = 255
        crops.append(piece)
    if return_debug:
        return crops, {"h": h, "centres": centres, "scale": scale, "seps": seps}
    return crops
