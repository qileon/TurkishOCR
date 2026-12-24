"""Our own text reader (a small neural network).

How it reads a page:
1. Cut the page into text lines. The app uses split_lines_valleys. split_lines is the older way, for pages
   with empty rows between the lines.
2. Make every line 32 pixels high.
3. The network looks at the line from left to right and guesses a character at each step.
4. Turn the guesses into text. The plain way removes repeated guesses and "nothing here" guesses (read_lines).
   The app uses a Turkish language model for this step (lm_decode.py).

The trained network is in models/ataturk_v20.pt. It was trained with train_ataturk.py.
"""

# tools this file needs: file paths, numbers, the neural network library and picture handling
from pathlib import Path

import os

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

# the folder where this file lives
HERE = Path(__file__).resolve().parent
# our newest network, trained on real Turkish handwriting (train_ataturk.py)
MODEL_PATH = HERE / "models" / "ataturk_v20.pt"
LINE_H = int(os.environ.get("TURKISHOCR_LINE_H", "32"))  # every line is scaled to this height (32 or 64)

# The characters the network can write. Number 0 means "nothing here".
CHARS = " " + "abcçdefgğhıijklmnoöprsştuüvyzqwxâîû" + "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWXÂÎÛ" + "0123456789.,;:!?'-()/\""
# gives every character a number, because the network works with numbers
INDEX = {c: i + 1 for i, c in enumerate(CHARS)}


# ---------- text <-> numbers ----------

# turns text into a list of numbers for the network
def encode(text):
    return [INDEX[c] for c in text if c in INDEX]


# turns the network's numbers back into text
def decode(ids):
    """Remove repeated guesses and "nothing here" guesses."""
    # walks through the guesses and keeps a character only when it is new and not 'nothing here'
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(CHARS[i - 1])
        prev = i
    return "".join(out)


# ---------- line images -> numbers ----------

# makes a line picture the standard height so every line looks alike to the network
def prepare(gray):
    """Scale a line picture to LINE_H pixels high, keeping its shape."""
    # works out the new width so the letters keep their shape, then resizes
    h, w = gray.shape[:2]
    new_w = max(int(round(w * LINE_H / h)), 8)
    return np.asarray(Image.fromarray(gray).resize((new_w, LINE_H), Image.LANCZOS), np.uint8)


# turns a gray picture into numbers where ink is high and paper is low
def to_tensor(gray):
    """Ink becomes close to 1, paper close to 0."""
    # stretches the gray levels so dark and light parts are clear, then flips them so ink is bright
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    x = np.clip((hi - g) / max(hi - lo, 1.0), 0, 1)
    return torch.from_numpy(x)[None]


# packs several line pictures into one block so the network can read them together
def batch_tensors(images):
    # makes an empty block and copies each line into it, leaving blank space after short lines
    widths = torch.tensor([im.shape[-1] for im in images])
    batch = torch.zeros(len(images), 1, images[0].shape[-2], int(widths.max()))
    for i, im in enumerate(images):
        batch[i, :, :, : im.shape[-1]] = im
    return batch, widths


# ---------- the network ----------

# the network itself: it looks at the shapes of letters and then reads them in order, left to right
class CRNN(nn.Module):
    """Convolution layers find the shapes of letters, an LSTM reads them in order."""

    # builds the layers of the network
    def __init__(self, n_classes=len(CHARS) + 1):
        super().__init__()

        # a small helper that makes one group of picture-looking layers
        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers

        # the picture-looking part: finds strokes and letter shapes
        self.cnn = nn.Sequential(
            *block(1, 32, (2, 2)),
            *block(32, 64, (2, 2)),
            *block(64, 128, None),
            *block(128, 128, (2, 1)),
            *block(128, 192, (2, 1)),
        )
        # the reading part: remembers what came before and after to guess each character
        self.proj = nn.Linear(192 * 2, 128)
        self.rnn = nn.LSTM(128, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.out = nn.Linear(256, n_classes)

    # tells how many guesses the network makes for a line of a given width
    @staticmethod
    def out_lengths(widths):
        return widths // (8 if LINE_H == 64 else 4)

    # sends a line picture through the network and returns its guesses
    def forward(self, x):
        # With 64 px lines the first block sees the dots and tails of i/ı, ş/s, ğ/g sharply;
        # then one extra halving (no weights) gives the rest of the network the same size as before,
        # so a network trained on 32 px lines can go on learning from 64 px lines.
        f = self.cnn[:4](x)
        if LINE_H == 64:
            f = nn.functional.max_pool2d(f, 2)
        # the rest of the picture layers, then the reading part gives a guess for each step
        f = self.cnn[4:](f)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        f, _ = self.rnn(torch.relu(self.proj(f)))
        return self.out(f)


# reads a list of line pictures and returns the text of each line
@torch.no_grad()
def read_lines(model, grays, batch_size=16):
    # reads the lines in small groups, so the computer does not run out of memory
    texts = []
    for start in range(0, len(grays), batch_size):
        # prepares each line picture for the network
        chunk = [to_tensor(prepare(g) if g.shape[0] != LINE_H else g) for g in grays[start : start + batch_size]]
        # the network guesses the most likely character at each step
        batch, widths = batch_tensors(chunk)
        best = model(batch.to(next(model.parameters()).device)).argmax(-1).cpu()  # works on the graphics card too
        # turns the guesses into text for each line
        for ids, n in zip(best, model.out_lengths(widths)):
            texts.append(decode(ids[: int(n)].tolist()))
    return texts


# ---------- cutting a page into lines ----------

# finds the gray level that splits dark ink from light paper
def _dark_limit(gray):
    """Otsu's method: the gray level that best separates ink from paper."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    # tries every gray level and keeps the one that separates ink and paper best
    total, sum_all = gray.size, np.dot(np.arange(256), hist)
    w0 = sum0 = 0.0
    best, limit = -1.0, 128.0
    for t in range(256):
        w0 += hist[t]
        if w0 == 0 or w0 == total:
            continue
        sum0 += t * hist[t]
        m0, m1 = sum0 / w0, (sum_all - sum0) / (total - w0)
        between = w0 * (total - w0) * (m0 - m1) ** 2
        if between > best:
            best, limit = between, t
    return limit


# cuts a page picture into pictures of single text lines
def split_lines(gray):
    """Count dark pixels in every row. Rows with ink belong to a text line."""
    # shrinks the page to a standard width, blurs it a little, and marks dark pixels as ink
    h, w = gray.shape
    scale = 1200 / w
    small = np.asarray(Image.fromarray(gray).resize((1200, max(int(h * scale), 1)), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.8)))
    dark = small < _dark_limit(small) * 0.9
    bh, bw = dark.shape  # ignore the edges, where scanners leave shadows
    dark[: int(bh * 0.02)] = False
    dark[-int(bh * 0.02) :] = False
    dark[:, : int(bw * 0.03)] = False
    dark[:, -int(bw * 0.03) :] = False

    # counts the ink in each row, so rows with writing stand out from empty rows
    ink_per_row = np.convolve(dark.sum(axis=1).astype(float), np.ones(3) / 3, mode="same")
    ref = np.percentile(ink_per_row[ink_per_row > 0], 90) if (ink_per_row > 0).any() else 1.0
    has_ink = ink_per_row > 0.08 * ref

    runs, start = [], None  # groups of rows with ink
    for i, v in enumerate(has_ink):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(has_ink)])

    lines = []  # join pieces of one line (dots, accents) with tiny gaps between them
    for a, b in runs:
        if lines and a - lines[-1][1] <= 4:
            lines[-1][1] = b
        else:
            lines.append([a, b])
    # finds the usual height of a text line on this page
    heights = [b - a for a, b in lines if b - a >= 14 * scale + 6]
    typical = float(np.median(heights)) if heights else 0.0

    # cuts out each line, skips specks and things too tall, and adds a little space around it
    crops = []
    for a, b in lines:
        if b - a < max(10, typical * 0.35) or b - a > typical * 2.4:
            continue  # too thin (a speck) or too tall (not a line)
        cols = np.where(dark[a:b].sum(axis=0) > 0)[0]
        if len(cols) < 20:
            continue
        pad_y, pad_x = int(4 / scale), int(10 / scale)
        y0, y1 = max(int(a / scale) - pad_y, 0), min(int(b / scale) + pad_y, h)
        x0, x1 = max(int(cols.min() / scale) - pad_x, 0), min(int(cols.max() / scale) + pad_x, w)
        crops.append(gray[y0:y1, x0:x1])
    return crops


# ---------- reading a page ----------

# keeps the loaded model here so we load it only once
_MODEL = None


# loads the trained network from a file and puts it in reading mode
def load_model(path=MODEL_PATH):
    model = CRNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


# works out how sure the network is about what it read, from 0 to 1
@torch.no_grad()
def how_sure(model, grays, batch_size=16):
    """How sure the network is, from 0 to 1: the average chance it gave to the characters it wrote."""
    # goes through the lines in groups and collects how sure the network was for each character
    chances = []
    for start in range(0, len(grays), batch_size):
        chunk = [to_tensor(prepare(g) if g.shape[0] != LINE_H else g) for g in grays[start : start + batch_size]]
        batch, widths = batch_tensors(chunk)
        best = model(batch).softmax(-1).max(-1)
        for chance, ids, n in zip(best.values, best.indices, model.out_lengths(widths)):
            chance, ids = chance[: int(n)], ids[: int(n)]
            chances.extend(chance[ids != 0].tolist())  # only steps where it wrote a character
    return float(np.mean(chances)) if chances else 0.0


# gets the line pictures of a page, cleaning phone photos first if needed
def page_lines(image_path, photo=False, joined=False):
    """The line pictures of a page. photo=True: a phone photo, so we clean it first (see clean_photo.py).
    joined=True: joined-up handwriting, so we cut at the rows with the least ink (split_lines_valleys)."""
    # a phone photo is cleaned first; a normal scan is just made gray
    if photo:
        from clean_photo import clean_photo
        columns = clean_photo(image_path)
    else:
        columns = [np.asarray(Image.open(image_path).convert("L"))]
    # picks the method that cuts the page into lines, then cuts every column of the page
    cut = split_lines_valleys if joined else split_lines
    return [line for column in columns for line in cut(column)]


# reads a whole page and returns the text and how sure the model is
def read_page_sure(image_path, photo=False, model=None):
    """Image in, (text, how sure) out, with our own network (or the given one)."""
    # loads the model the first time it is needed and reuses it later
    global _MODEL
    if model is None:
        if _MODEL is None:
            _MODEL = load_model()
        model = _MODEL
    # cuts the page into lines, reads each line, and joins them with line breaks
    lines = page_lines(image_path, photo)
    return "\n".join(read_lines(model, lines)), how_sure(model, lines)


# reads a whole page and returns only the text
def read_page(image_path, photo=False, model=None):
    """Image in, text out, with our own network."""
    return read_page_sure(image_path, photo, model)[0]


# cuts joined-up handwriting into lines by finding where there is the least ink between lines
def split_lines_valleys(gray):
    """Cut joined-up handwriting into lines.

    In joined-up writing the tails of one line touch the next line, so there is no empty row
    between lines. Instead we count ink in every row, smooth it, estimate the usual distance between
    lines, and cut at the row with the least ink between two lines.
    """
    # shrinks the page to a standard width and marks dark pixels as ink
    h, w = gray.shape
    scale = 1200 / w
    small = np.asarray(Image.fromarray(gray).resize((1200, max(int(h * scale), 1)), Image.LANCZOS))
    dark = small < _dark_limit(small) * 0.9
    dark[:, dark.mean(axis=0) > 0.3] = False  # long vertical rules (page margin lines)
    bh, bw = dark.shape
    dark[: int(bh * 0.02)] = False
    dark[-int(bh * 0.02):] = False
    # counts the ink in each row
    rows = dark.sum(axis=1).astype(float)
    # usual distance between lines: the strongest repeat in the row counts
    centered = rows - rows.mean()
    auto = np.correlate(centered, centered, mode="full")[len(rows) - 1:]
    lo, hi = max(len(rows) // 40, 15), max(len(rows) // 6, len(rows) // 40 + 2)  # a page has about 6 to 40 lines
    if len(rows) < 600:  # a short picture (a note or a cut-out) may hold only 2 or 3 lines
        hi = max(len(rows) // 2, lo + 2)
    below = np.where(auto[lo:hi] <= 0)[0]  # skip the bump around zero shift: it is one line, not the spacing
    lo = lo + int(below[0]) if len(below) else lo
    spacing = lo + int(np.argmax(auto[lo:hi]))
    # smooths the ink counts so small bumps do not confuse the cutting
    smooth = np.convolve(rows, np.ones(max(spacing // 4, 3)) / max(spacing // 4, 3), mode="same")
    # cut points: the lowest row in every window of one line spacing
    cuts, y = [], 0
    while y < len(smooth):
        window = smooth[y: y + spacing]
        if len(window) == 0:
            break
        cuts.append(y + int(np.argmin(window)))
        y = cuts[-1] + max(int(spacing * 0.6), 1)
    cuts = sorted(set([0] + cuts + [len(smooth)]))
    # cuts out each line picture, skipping empty or very thin pieces
    crops = []
    for a, b in zip(cuts, cuts[1:]):
        band = dark[a:b]
        if b - a < spacing * 0.4 or band.sum() < 0.02 * spacing * bw * 0.05:
            continue  # too thin or nearly empty
        cols = np.where(band.sum(axis=0) > 0)[0]
        if len(cols) < 20:
            continue
        pad_x = int(10 / scale)
        y0, y1 = int(a / scale), min(int(b / scale), h)
        x0, x1 = max(int(cols.min() / scale) - pad_x, 0), min(int(cols.max() / scale) + pad_x, w)
        crops.append(gray[y0:y1, x0:x1])
    return crops
