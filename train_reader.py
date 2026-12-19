"""Sprint 2: train our own reader.

We have no real handwritten lines to learn from, so the program draws new text lines
all the time: a piece of one of our letters (or random words from them), in a random
font, on old paper, with worn ink. The network sees a new picture at every step.
Only the 10 training letters are used. The 3 test letters are kept for testing.

Usage (from the Sprint2-Project folder):
    python train_reader.py --minutes 50

The result is saved to models/my_training.pt, so the model we tested (models/crnn.pt)
is not overwritten.
"""

import argparse
import random
import re
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch import nn

from make_pages import FONT_DIR, HANDWRITING_FONTS, load_letters
from people_letters import people_line
from metrics import edit_distance
from own_reader import CRNN, HERE, INDEX, LINE_H, batch_tensors, encode, prepare, read_lines, to_tensor

TYPEWRITER_FONTS = ["cour.ttf", "courbd.ttf", "consola.ttf", "lucon.ttf"]
# Sprint 3: more handwriting fonts for photo-style lines.
# The second group has no ğ, ş or İ, so we use it only for lines without those letters.
PHOTO_FONTS = HANDWRITING_FONTS + ["segoeprb.ttf", "comici.ttf", "JUICE___.TTF", "MISTRAL.TTF"]
PHOTO_FONTS_NO_GS = ["LHANDW.TTF", "ITCKRIST.TTF", "BRADHITC.TTF", "PRISTINA.TTF", "TEMPSITC.TTF", "GIGI.TTF"]


# ---------- which text to draw ----------

def cut_into_lines(letters, lo=20, hi=60):
    """Cut the letters into pieces of 20 to 60 characters, at word ends."""
    out = []
    for letter in letters:
        for para in letter.split("\n"):
            current = ""
            for word in para.split():
                trial = f"{current} {word}".strip()
                if len(trial) > hi and len(current) >= lo:
                    out.append(current)
                    current = word
                else:
                    current = trial
            if len(current) >= 8:
                out.append(current)
    return out


class TextSource:
    """A real piece of a letter, or random words, so the network cannot learn the letters by heart."""

    def __init__(self, split, random_words=0.35, big_text=True):
        letters = load_letters(split)
        self.lines = cut_into_lines(letters)
        self.words = sorted({w for letter in letters for w in letter.split()})
        self.random_words = random_words
        self.big = big_turkish_text() if (big_text and split == "train") else []

    def draw(self, rng):
        if self.big and rng.random() < 0.4:  # Sprint 3: a piece of public-domain Turkish text
            words = rng.choice(self.big).split()
            n = rng.randint(2, 8)
            start = rng.randint(0, max(len(words) - n, 0))
            return " ".join(words[start: start + n])
        if rng.random() < self.random_words:
            return " ".join(rng.choice(self.words) for _ in range(rng.randint(3, 9)))
        return rng.choice(self.lines)


def big_turkish_text():
    """Sprint 3: the downloaded public-domain Turkish texts (Nutuk, speeches, 1931 history books),
    without anything that shares a 5-word run with the test or check pages of Atatürk's letter."""
    folder = HERE / "data" / "lm_text" / "pages"
    if not folder.exists():
        return []
    from lm_decode import held_out_word_runs, word_runs

    held = held_out_word_runs((15, 18, 19, 20, 21))
    lines = []
    for f in sorted(folder.glob("*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = "".join(c for c in line if c in INDEX).strip()
            if len(line.split()) >= 3 and not word_runs(line) & held:
                lines.append(line)
    return lines


# ---------- drawing one line ----------

_FONTS = {}


def _font(name, size):
    if (name, size) not in _FONTS:
        _FONTS[(name, size)] = ImageFont.truetype(str(FONT_DIR / name), size)
    return _FONTS[(name, size)]


def _smooth_noise(shape, nrng, cell):
    h, w = shape
    small = nrng.random((max(h // cell, 2), max(w // cell, 2))).astype(np.float32)
    big = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(big, np.float32) / 255.0


def _wear(ink, rng, nrng):
    """Old ink: thicker or thinner strokes, uneven ink, small gaps, specks."""
    img = Image.fromarray((np.clip(ink, 0, 1) * 255).astype(np.uint8))
    roll = rng.random()
    if roll < 0.3:
        img = img.filter(ImageFilter.MaxFilter(3))
    elif roll < 0.55:
        img = img.filter(ImageFilter.MinFilter(3))
    ink = np.asarray(img, np.float32) / 255.0
    if rng.random() < 0.7:
        ink *= 0.55 + 0.45 * _smooth_noise(ink.shape, nrng, rng.choice([12, 24, 48]))
    if rng.random() < 0.5:
        gaps = _smooth_noise(ink.shape, nrng, 5) > rng.uniform(0.78, 0.9)
        ink = np.where(gaps, ink * 0.25, ink)
    if rng.random() < 0.5:
        specks = nrng.random(ink.shape) > rng.uniform(0.992, 0.999)
        ink = np.maximum(ink, specks * nrng.uniform(0.3, 0.9, ink.shape))
    return ink


def draw_line(text, style, font_name, size, rng):
    """Draw one line of text on old paper and return it LINE_H pixels high."""
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    font = ImageFont.truetype(str(FONT_DIR / font_name), size)
    words = text.split()
    pad, space = 24, font.getlength(" ")
    width = int(font.getlength(text) * 1.25 + 2 * pad + 12 * len(words))
    h, height = int(size * 2.0), int(size * 2.2)
    ink = np.zeros((height, width), np.float32)
    x, top = float(pad), size * 0.5
    slant = rng.uniform(-0.8, 0.8)
    for word in words:
        w = int(font.getlength(word)) + 24
        layer = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(layer)
        if style == "typewriter":  # every typed letter is a bit different
            cx = 12.0
            for ch in word:
                f = _font(font_name, size + rng.choice([-2, -1, 0, 0, 1, 2]))
                fill = rng.randint(60, 255) if rng.random() < 0.15 else rng.randint(150, 255)
                d.text((cx, h * 0.3 + rng.uniform(-2.2, 2.2)), ch, font=f, fill=fill)
                cx += font.getlength(ch) + rng.uniform(-1.5, 1.8)
            jitter_y = 0.0
        else:
            d.text((12, h * 0.3), word, font=font, fill=255)
            layer = layer.rotate(rng.uniform(-2.5, 2.5) + slant, resample=Image.BICUBIC, expand=True)
            jitter_y = rng.uniform(-4, 4)
        arr = np.asarray(layer, np.float32) / 255.0
        y0 = int(top + jitter_y - h * 0.3 - (arr.shape[0] - h) / 2)
        x0 = int(x - 12 - (arr.shape[1] - w) / 2)
        ys, xs = max(y0, 0), max(x0, 0)
        ye, xe = min(y0 + arr.shape[0], height), min(x0 + arr.shape[1], width)
        if ye > ys and xe > xs:
            ink[ys:ye, xs:xe] = np.maximum(ink[ys:ye, xs:xe], arr[ys - y0 : ye - y0, xs - x0 : xe - x0])
        x += font.getlength(word) + space * (1.0 if style == "typewriter" else rng.uniform(0.8, 1.5))

    ink = _wear(ink, rng, nrng)
    rows, cols = np.where(ink > 0.15)
    if len(rows) == 0:
        return np.full((LINE_H, LINE_H), 255, np.uint8)
    my, mx = rng.randint(3, 12), rng.randint(6, 20)
    ink = ink[max(rows.min() - my, 0) : min(rows.max() + my, height), max(cols.min() - mx, 0) : min(cols.max() + mx, width)]
    hh, ww = ink.shape

    # old paper: color, light change from side to side, grain, sometimes a stain or a ruled line
    base = np.array([nrng.uniform(225, 250), nrng.uniform(218, 244), nrng.uniform(190, 228)], np.float32)
    paper = np.ones((hh, ww, 3), np.float32) * base
    paper += (np.linspace(0, 1, ww)[None, :] * nrng.uniform(-14, 14))[..., None]
    paper += nrng.normal(0, 3.5, (hh, ww))[..., None]
    if nrng.random() < 0.4:
        cx, cy, r = nrng.uniform(0, ww), nrng.uniform(0, hh), nrng.uniform(15, 70)
        yy, xx = np.mgrid[0:hh, 0:ww]
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2)))
        paper *= 1 - blob[..., None] * np.array([0.10, 0.17, 0.30], np.float32) * nrng.uniform(0.4, 1.0)
    if nrng.random() < 0.3:
        paper[min(int(hh * rng.uniform(0.7, 0.95)), hh - 1)] *= nrng.uniform(0.86, 0.94)

    if style == "typewriter":
        ink_color = np.array([40, 40, 48], np.float32)
    else:
        ink_color = np.array(rng.choice([[25, 35, 110], [20, 20, 30], [40, 50, 130]]), np.float32)
    k = (ink * nrng.uniform(0.6, 1.0))[..., None]
    img = Image.fromarray(np.clip(paper * (1 - k) + ink_color * k, 0, 255).astype(np.uint8))
    img = img.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC, expand=True, fillcolor=tuple(int(c) for c in base))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.4)))
    w0, h0 = img.size
    img = img.resize((max(int(w0 * rng.uniform(0.85, 1.2)), 8), h0), Image.BICUBIC)
    return prepare(np.asarray(img.convert("L")))


def photo_line(text, rng):
    """Sprint 3: a line as it looks in a phone photo of notes after clean_photo.
    Colored pens become lighter gray, small photos are blurry, the line is more tilted,
    and pieces of the lines above and below often get into the cut."""
    fonts = PHOTO_FONTS + ([] if set(text) & set("ğşİĞŞ") else PHOTO_FONTS_NO_GS)
    gray = draw_line(text, "handwriting", rng.choice(fonts), rng.randint(36, 54), rng).astype(np.float32)
    gray = np.clip(gray / max(np.percentile(gray, 80), 1) * 270, 0, 255)  # paper becomes white
    ink = (255 - gray) * rng.uniform(0.35, 1.0)  # light pens
    h, w = ink.shape
    if rng.random() < 0.5:  # pieces of the neighbor lines at the top or bottom
        other = 255 - draw_line(text[::-1], "handwriting", rng.choice(PHOTO_FONTS), 44, rng).astype(np.float32)
        cut = rng.randint(3, 8)
        ow = min(w, other.shape[1])
        if rng.random() < 0.5:
            ink[:cut, :ow] = np.maximum(ink[:cut, :ow], other[-cut:, :ow])
        else:
            ink[-cut:, :ow] = np.maximum(ink[-cut:, :ow], other[:cut, :ow])
    img = Image.fromarray(np.clip(255 - ink, 0, 255).astype(np.uint8))
    img = img.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=255)
    if rng.random() < 0.4:  # small, blurry photo
        small_h = rng.randint(16, 24)
        img = img.resize((max(img.width * small_h // img.height, 4), small_h), Image.BILINEAR)
    return prepare(np.asarray(img))


def random_line(source, rng):
    roll = rng.random()
    text = re.sub(r"\s+", " ", source.draw(rng)).strip()
    if roll < 0.40:  # Sprint 3: letters written by real people
        img = Image.fromarray(people_line(text, rng)).rotate(rng.uniform(-2.5, 2.5), resample=Image.BICUBIC, expand=True, fillcolor=255)
        return prepare(np.asarray(img)), text
    if roll < 0.65:
        return photo_line(text, rng), text
    style = "typewriter" if roll < 0.80 else "handwriting"
    font = rng.choice(TYPEWRITER_FONTS if style == "typewriter" else HANDWRITING_FONTS)
    size = rng.randint(34, 42) if style == "typewriter" else rng.randint(38, 50)
    return draw_line(text, style, font, size, rng), text


# ---------- training ----------

class LineStream(torch.utils.data.IterableDataset):
    """A never-ending stream of new training lines."""

    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        source = TextSource("train")
        while True:
            gray, text = random_line(source, rng)
            if all(c in INDEX for c in text):
                yield to_tensor(gray), torch.tensor(encode(text))


def collate(items):
    images, targets = zip(*items)
    batch, widths = batch_tensors(list(images))
    return batch, widths, torch.cat(targets), torch.tensor([len(t) for t in targets])


def test_lines(n=300, seed=99):
    """300 lines from the 3 test letters, to check the network while it learns."""
    rng, source, items = random.Random(seed), TextSource("dev"), []
    while len(items) < n:
        gray, text = random_line(source, rng)
        if all(c in INDEX for c in text):
            items.append((gray, text))
    return items


def train(minutes, out, batch_size=32, lr=2e-3, workers=3, start=None):
    torch.set_num_threads(max(torch.get_num_threads() - workers, 2))
    check = test_lines()
    model = CRNN()
    if start:  # go on from a network we trained before
        model.load_state_dict(torch.load(start, map_location="cpu"))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = torch.utils.data.DataLoader(LineStream(seed=1), batch_size=batch_size, collate_fn=collate, num_workers=workers)
    out.parent.mkdir(exist_ok=True)

    deadline = time.time() + minutes * 60
    best, step, running = 9.0, 0, 0.0
    for batch, widths, targets, lengths in loader:
        done = 1 - (deadline - time.time()) / (minutes * 60)
        for g in opt.param_groups:  # learning rate: slow start, then slowly smaller
            g["lr"] = lr * min(1.0, step / 200) * (0.5 * (1 + np.cos(np.pi * min(done, 1.0))) * 0.97 + 0.03)
        model.train()
        logp = model(batch).log_softmax(-1).permute(1, 0, 2)
        loss = ctc(logp, targets, model.out_lengths(widths), lengths)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:  # check on the test lines, keep the best network
            model.eval()
            preds = read_lines(model, [g for g, _ in check])
            score = sum(edit_distance(t, p) for (_, t), p in zip(check, preds)) / sum(len(t) for _, t in check)
            if score < best:
                best = score
                torch.save(model.state_dict(), out)
            left = max(deadline - time.time(), 0) / 60
            print(f"step {step:5d}  loss {running:.3f}  test line CER {score:.3f}  best {best:.3f}  {left:.0f} min left", flush=True)
        if time.time() > deadline:
            break
    print(f"best test line CER {best:.3f}, saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=50)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--start", help="go on from this trained network, for example models/crnn.pt")
    parser.add_argument("--out", default="models/my_training.pt")
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()
    train(args.minutes, HERE / args.out, lr=args.lr, workers=args.workers, start=args.start)
