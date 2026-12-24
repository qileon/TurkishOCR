"""Make a phone photo of a page look like a clean scan.

Real pages are phone photos: shadows, colored paper, tilted pages, two columns. This file has a tool for each.
The app (page_reader.py) uses remove_shadows and straighten. clean_photo at the bottom is our first way, with
all the steps:
1. Make it smaller (phone photos can be 4000 pixels wide).
2. Remove paper color and highlighter: keep only the brightest color channel of each pixel.
   Blue paper and pink highlighter are bright in one channel, real ink is dark in all of them.
   Then remove shadows: divide every pixel by the brightness of the paper around it.
   Then remove the desk edges: long dark stripes along the page.
3. Straighten a tilted page: try turns up to 45 degrees and keep the one where text rows are clearest.
4. Split two columns: look for an empty vertical strip in the middle of the page.
"""

# imports: number tools and picture tools
import numpy as np
from PIL import Image, ImageFilter

# the longest side a photo may have, in pixels
MAX_SIDE = 1600


# makes a big phone photo smaller so it is faster to work with
def shrink(img):
    # work out how much smaller the photo must be
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    # resize it, or keep it as it is if it is already small
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS) if scale < 1 else img


# keeps only the brightest color of each pixel so colored paper and highlighter turn light
def brightest_channel(img):
    return Image.fromarray(np.asarray(img.convert("RGB")).max(axis=2))


# paints long dark stripes (desk or page edges) white
def remove_edges(gray):
    """A column that is dark for over 30% of the page, or a row for over half of it, is an edge, not text."""
    # work on a copy and find the dark ink pixels
    g = gray.copy()
    ink = ink_mask(g)
    # paint these dark columns and rows white
    g[:, ink.mean(axis=0) > 0.3] = 255
    g[ink.mean(axis=1) > 0.5, :] = 255
    return g


# makes the paper white and keeps the ink dark, so shadows disappear
def remove_shadows(gray_img):
    """Paper becomes white, ink stays dark, shadows disappear."""
    # make a small copy to work faster
    small = gray_img.resize((max(gray_img.width // 4, 1), max(gray_img.height // 4, 1)))
    # estimate the paper brightness around each spot (the max filter removes the ink)
    paper = small.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(6))  # MaxFilter removes the ink
    paper = np.asarray(paper.resize(gray_img.size, Image.BILINEAR), np.float32)
    # divide every pixel by the paper brightness around it so paper turns white and shadows vanish
    g = np.asarray(gray_img, np.float32)
    flat = np.clip(g / np.maximum(paper, 1) * 255, 0, 255)
    # stretch so that light gray ink becomes darker
    lo = np.percentile(flat, 1)
    flat = np.clip((flat - lo) / max(255 - lo, 1) * 255, 0, 255)
    return flat.astype(np.uint8)


# marks which pixels are dark enough to be ink
def ink_mask(gray):
    return gray < 170


# turns the page by an angle and scores how clearly the text rows stand out
def _row_score(small, angle):
    # turn the small picture
    turned = np.asarray(small.rotate(angle, resample=Image.BILINEAR, fillcolor=255))
    # a high number means rows are either full of ink or empty, so the text is straight
    return ink_mask(turned).sum(axis=1).astype(float).var()


# turns a tilted page until the text rows are straight
def straighten(gray):
    """Straight text gives rows that are either full of ink or empty, so their counts vary the most.
    First try every degree from -45 to 45, then look closer around the best one."""
    # make a small copy for speed
    img = Image.fromarray(gray)
    small = img.resize((max(img.width // 3, 1), max(img.height // 3, 1)))
    # try every whole degree from -45 to 45 and keep the best one
    best = max(range(-45, 46), key=lambda a: _row_score(small, a))
    # then try small steps around that best angle
    best = max(np.arange(best - 1, best + 1.01, 0.25), key=lambda a: _row_score(small, a))
    # if the page is already straight, leave it as it is
    if abs(best) < 0.25:
        return gray
    # turn the full-size page by the best angle
    return np.asarray(img.rotate(best, resample=Image.BICUBIC, fillcolor=255, expand=True))


# cuts the page into one or two columns by finding an empty strip in the middle
def split_columns(gray):
    """Return one picture per column (one or two)."""
    # the size of the page
    h, w = gray.shape
    # count the ink in each vertical strip (skipping top and bottom edges) and smooth the numbers
    ink = ink_mask(gray)[int(h * 0.05): int(h * 0.95)].sum(axis=0).astype(float)
    ink = np.convolve(ink, np.ones(9) / 9, mode="same")
    # mark strips with almost no ink as empty
    empty = ink < 0.02 * max(ink.max(), 1)
    # the widest empty strip in the middle half of the page
    best, start = (0, 0), None
    # scan the middle of the page for empty strips
    for x in range(int(w * 0.25), int(w * 0.75)):
        if empty[x] and start is None:
            start = x
        if (not empty[x] or x == int(w * 0.75) - 1) and start is not None:
            if x - start > best[1] - best[0]:
                best = (start, x)
            start = None
    # if the empty gap is too narrow, it is a single column
    if best[1] - best[0] < w * 0.02:
        return [gray]
    # cut the page in the middle of the gap
    cut = (best[0] + best[1]) // 2
    left, right = gray[:, :cut], gray[:, cut:]
    # keep a column only if it has a fair share of ink
    total = ink.sum()
    parts = [p for p, s in ((left, ink[:cut].sum()), (right, ink[cut:].sum())) if s > 0.1 * total]
    return parts or [gray]


# the main step: turns a phone photo into clean column pictures ready for reading
def clean_photo(image_path):
    """Photo in, list of clean column pictures out (gray, white paper, straight)."""
    # open the photo, shrink it and keep the brightest color of each pixel
    img = brightest_channel(shrink(Image.open(image_path)))
    # remove shadows and edges, straighten the page, then remove edges again
    gray = remove_edges(straighten(remove_edges(remove_shadows(img))))
    # split the page into columns
    return split_columns(gray)
