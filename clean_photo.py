"""Sprint 3: make a phone photo of a page look like a clean scan.

Real pages are phone photos: shadows, colored paper, tilted pages, two columns.
Our reader was made for clean pages, so we clean the photo first:
1. Make it smaller (phone photos can be 4000 pixels wide).
2. Remove paper color and highlighter: keep only the brightest color channel of each pixel.
   Blue paper and pink highlighter are bright in one channel, real ink is dark in all of them.
   Then remove shadows: divide every pixel by the brightness of the paper around it.
   Then remove the desk edges: long dark stripes that run along the whole page.
3. Straighten a tilted page: try turns up to 45 degrees and keep the one where text rows are clearest.
4. Split two columns: look for an empty vertical strip in the middle of the page.
"""

import numpy as np
from PIL import Image, ImageFilter

MAX_SIDE = 1600


def shrink(img):
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS) if scale < 1 else img


def brightest_channel(img):
    return Image.fromarray(np.asarray(img.convert("RGB")).max(axis=2))


def remove_edges(gray):
    """Columns or rows that are dark almost from end to end are desk or page edges, not text."""
    g = gray.copy()
    ink = ink_mask(g)
    g[:, ink.mean(axis=0) > 0.3] = 255
    g[ink.mean(axis=1) > 0.5, :] = 255
    return g


def remove_shadows(gray_img):
    """Paper becomes white, ink stays dark, shadows disappear."""
    small = gray_img.resize((max(gray_img.width // 4, 1), max(gray_img.height // 4, 1)))
    paper = small.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(6))  # MaxFilter removes the ink
    paper = np.asarray(paper.resize(gray_img.size, Image.BILINEAR), np.float32)
    g = np.asarray(gray_img, np.float32)
    flat = np.clip(g / np.maximum(paper, 1) * 255, 0, 255)
    # stretch so that light gray ink becomes darker
    lo = np.percentile(flat, 1)
    flat = np.clip((flat - lo) / max(255 - lo, 1) * 255, 0, 255)
    return flat.astype(np.uint8)


def ink_mask(gray):
    return gray < 170


def _row_score(small, angle):
    turned = np.asarray(small.rotate(angle, resample=Image.BILINEAR, fillcolor=255))
    return ink_mask(turned).sum(axis=1).astype(float).var()


def straighten(gray):
    """Straight text gives rows that are either full of ink or empty, so their counts vary the most.
    First try every degree from -45 to 45, then look closer around the best one."""
    img = Image.fromarray(gray)
    small = img.resize((max(img.width // 3, 1), max(img.height // 3, 1)))
    best = max(range(-45, 46), key=lambda a: _row_score(small, a))
    best = max(np.arange(best - 1, best + 1.01, 0.25), key=lambda a: _row_score(small, a))
    if abs(best) < 0.25:
        return gray
    return np.asarray(img.rotate(best, resample=Image.BICUBIC, fillcolor=255, expand=True))


def split_columns(gray):
    """Return one picture per column (one or two)."""
    h, w = gray.shape
    ink = ink_mask(gray)[int(h * 0.05): int(h * 0.95)].sum(axis=0).astype(float)
    ink = np.convolve(ink, np.ones(9) / 9, mode="same")
    empty = ink < 0.02 * max(ink.max(), 1)
    # the widest empty strip in the middle half of the page
    best, start = (0, 0), None
    for x in range(int(w * 0.25), int(w * 0.75)):
        if empty[x] and start is None:
            start = x
        if (not empty[x] or x == int(w * 0.75) - 1) and start is not None:
            if x - start > best[1] - best[0]:
                best = (start, x)
            start = None
    if best[1] - best[0] < w * 0.02:
        return [gray]
    cut = (best[0] + best[1]) // 2
    left, right = gray[:, :cut], gray[:, cut:]
    # keep a column only if it has a fair share of ink
    total = ink.sum()
    parts = [p for p, s in ((left, ink[:cut].sum()), (right, ink[cut:].sum())) if s > 0.1 * total]
    return parts or [gray]


def clean_photo(image_path):
    """Photo in, list of clean column pictures out (gray, white paper, straight)."""
    img = brightest_channel(shrink(Image.open(image_path)))
    gray = remove_edges(straighten(remove_edges(remove_shadows(img))))
    return split_columns(gray)
