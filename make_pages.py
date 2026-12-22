"""Synthetic letter pages: Turkish text rendered with handwriting-style or typewriter fonts
on aged paper, with a matching transcription.

Usage (from the Sprint1-Project folder):
    python make_pages.py --out data/synthetic/new_train --n 10 --seed 1 --split train
    python make_pages.py --out data/synthetic/new_dev   --n 5  --seed 2 --split dev
"""

# brings in tools to read letters and draw pages
from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# finds the Turkish letters and the writing styles on this computer
PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS = PROJECT_ROOT / "data" / "corpus" / "letters_tr.txt"
FONT_DIR = Path(r"C:\Windows\Fonts")

# Fonts checked to contain every Turkish letter (including circumflex vowels).
HANDWRITING_FONTS = ["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf", "comic.ttf", "MTCORSVA.ttf"]
TYPEWRITER_FONTS = ["cour.ttf"]

# sets the paper size and saves three letters for checking the model
PAGE_W, PAGE_H = 1240, 1754  # A4 at 150 dpi
HOLDOUT_LETTERS = 3  # the last letters of the corpus are reserved for the dev split


# reads the letters for training or for checking the model
def load_letters(split: str) -> list[str]:
    # splits the file at each break and leaves out empty parts
    raw = [p.strip() for p in CORPUS.read_text(encoding="utf-8").split("---") if p.strip()]
    # keeps the last three letters apart from the training letters
    return raw[:-HOLDOUT_LETTERS] if split == "train" else raw[-HOLDOUT_LETTERS:]


# picks a whole letter or several sentences in a row
def pick_text(letters: list[str], rng: random.Random) -> str:
    """A whole letter, or a run of consecutive sentences from one."""
    # picks one letter and finds where each sentence ends
    letter = rng.choice(letters)
    sentences = re.split(r"(?<=[.!?])\s+", letter)
    # keeps short letters whole and sometimes keeps longer ones whole too
    if rng.random() < 0.4 or len(sentences) <= 3:
        return " ".join(sentences)
    # chooses how many sentences to use and where to start
    k = rng.randint(3, len(sentences))
    start = rng.randint(0, len(sentences) - k)
    return " ".join(sentences[start : start + k])


# breaks the text into lines that fit between the margins
def wrap(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[list[str]]:
    # tries adding one more word to the line
    lines, current = [], []
    for word in text.split():
        trial = " ".join(current + [word])
        # starts a new line if the extra word makes this one too wide
        if current and font.getlength(trial) > max_width:
            lines.append(current)
            current = [word]
        # keeps the word on this line if there is room
        else:
            current.append(word)
    # adds the last line if it has any words
    if current:
        lines.append(current)
    return lines


# keeps the writing style, font, size and number needed to make the same page again
@dataclass
class PageSpec:
    style: str  # "handwriting" or "typewriter"
    font: str
    size: int
    seed: int


# makes a sheet of paper look old
def _paper(rng: np.random.Generator) -> np.ndarray:
    # fills the page with a pale yellow color
    base = np.array([rng.uniform(232, 247), rng.uniform(224, 240), rng.uniform(196, 224)])
    paper = np.ones((PAGE_H, PAGE_W, 3), np.float32) * base
    # slow brightness drift plus fine grain
    # picks a bright spot near the middle and darkens the paper farther away
    yy, xx = np.mgrid[0:PAGE_H, 0:PAGE_W]
    cx, cy = rng.uniform(0.3, 0.7) * PAGE_W, rng.uniform(0.3, 0.7) * PAGE_H
    vignette = 1 - 0.12 * np.hypot((xx - cx) / PAGE_W, (yy - cy) / PAGE_H)
    paper *= vignette[..., None]
    # adds tiny light and dark spots to give the paper texture
    paper += rng.normal(0, 3.5, paper.shape[:2])[..., None]
    return paper


# adds up to three faded brown stains to the paper
def _stains(paper: np.ndarray, rng: np.random.Generator) -> None:
    # picks how many stains to add and where to put them
    yy, xx = np.mgrid[0:PAGE_H, 0:PAGE_W]
    for _ in range(rng.integers(0, 4)):
        cx, cy = rng.uniform(0, PAGE_W), rng.uniform(0, PAGE_H)
        # gives each stain a size and soft edges
        r = rng.uniform(60, 220)
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2)))
        # darkens the paper with a light or dark brown stain
        tint = np.array([0.10, 0.17, 0.30]) * rng.uniform(0.4, 1.0)  # brownish
        paper *= 1 - blob[..., None] * tint


# draws faint lines on some pages like those in a notebook
def _ruled_lines(paper: np.ndarray, spacing: int, top: int, rng: np.random.Generator) -> None:
    # leaves about half the pages without lines
    if rng.random() < 0.5:
        return
    # picks how dark the lines are and draws them at equal distances
    shade = rng.uniform(0.86, 0.94)
    for y in range(top, PAGE_H - 80, spacing):
        paper[y : y + 2, 60 : PAGE_W - 60] *= shade


# makes a page image and keeps a copy of the words that fit
def render_page(text: str, spec: PageSpec) -> tuple[Image.Image, str]:
    # uses the saved starting number for repeatable choices and loads the chosen font
    rng = random.Random(spec.seed)
    nrng = np.random.default_rng(spec.seed)
    font = ImageFont.truetype(str(FONT_DIR / spec.font), spec.size)

    # chooses the margins and the space between lines
    margin_x = rng.randint(110, 170)
    top = rng.randint(150, 230)
    line_h = int(spec.size * rng.uniform(1.55, 1.9))
    # fits the words on the page and copies the text with the same line breaks
    lines = wrap(text, font, PAGE_W - 2 * margin_x)
    max_lines = (PAGE_H - top - 120) // line_h
    lines = lines[:max_lines]
    transcript = "\n".join(" ".join(words) for words in lines)

    # starts with no ink and measures the space between words
    ink = np.zeros((PAGE_H, PAGE_W), np.float32)
    space = font.getlength(" ")
    drift_phase = rng.uniform(0, 6.28)
    # moves each line a little and picks a slight tilt for the handwriting
    for li, words in enumerate(lines):
        x = margin_x + rng.uniform(-8, 12)
        base_y = top + li * line_h + 6 * math.sin(drift_phase + li * 0.5)
        slant = rng.uniform(-0.8, 0.8)
        # makes a small blank picture big enough for one word
        for word in words:
            w = int(font.getlength(word)) + 24
            h = int(spec.size * 2.0)
            # gets the picture ready for drawing
            layer = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(layer)
            # draws typed words one letter at a time
            if spec.style == "typewriter":
                cx = 12.0
                for ch in word:
                    # changes the ink and height a little but keeps the typed word straight
                    shade = rng.randint(150, 255)
                    d.text((cx, h * 0.3 + rng.uniform(-1.2, 1.2)), ch, font=font, fill=shade)
                    cx += font.getlength(ch)
                angle = 0.0
            # draws a handwritten word in one piece and tilts it slightly
            else:
                d.text((12, h * 0.3), word, font=font, fill=255)
                angle = rng.uniform(-2.5, 2.5) + slant
                layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
            # finds where to put the word and moves handwritten words up or down a little
            arr = np.asarray(layer, np.float32) / 255.0
            jitter_y = 0 if spec.style == "typewriter" else rng.uniform(-5, 5)
            y0 = int(base_y + jitter_y - h * 0.3 - (arr.shape[0] - h) / 2)
            x0 = int(x - 12 - (arr.shape[1] - w) / 2)
            # checks which part of the word fits on the page
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + arr.shape[0], PAGE_H), min(x0 + arr.shape[1], PAGE_W)
            # keeps the darker ink where two words touch
            if ye > ys and xe > xs:
                region = arr[ys - y0 : ye - y0, xs - x0 : xe - x0]
                ink[ys:ye, xs:xe] = np.maximum(ink[ys:ye, xs:xe], region)
            # leaves an even gap after typed words and a varied gap after handwritten words
            x += font.getlength(word) + space * (1.0 if spec.style == "typewriter" else rng.uniform(0.8, 1.5))

    # makes the paper and adds any stains and notebook lines
    paper = _paper(nrng)
    _stains(paper, nrng)
    _ruled_lines(paper, line_h, top + int(spec.size * 0.9), nrng)

    # uses dark gray for typing and blue or nearly black for handwriting
    if spec.style == "typewriter":
        ink_color = np.array([40, 40, 48], np.float32)
    else:
        ink_color = rng.choice([np.array([25, 35, 110]), np.array([20, 20, 30]), np.array([40, 50, 130])]).astype(np.float32)
    # lets some paper show through the ink so it looks faded
    strength = rng.uniform(0.7, 1.0)  # faded ink
    k = (ink * strength)[..., None]
    page = paper * (1 - k) + ink_color * k

    # tilts and softens the picture like a scanned page
    image = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))
    angle = rng.uniform(-1.6, 1.6)  # scanner skew
    image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=tuple(int(c) for c in paper[5, 5]))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return image, transcript


# saves a set of page pictures with their correct text and writing details
def generate(out: Path, n: int, seed: int, split: str, style: str = "mixed") -> None:
    # makes separate folders for pictures and text
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    # reads the letters and gets ready to record how each page was made
    letters = load_letters(split)
    rng = random.Random(seed)
    meta = []
    # chooses handwriting or typing for each page and finds matching fonts
    for i in range(n):
        page_style = style if style != "mixed" else ("typewriter" if rng.random() < 0.35 else "handwriting")
        fonts = TYPEWRITER_FONTS if page_style == "typewriter" else HANDWRITING_FONTS
        # picks a font and a letter size for this style
        spec = PageSpec(
            style=page_style,
            font=rng.choice(fonts),
            size=rng.randint(38, 50) if page_style == "handwriting" else rng.randint(34, 40),
            # gives the page a number so its random choices can be repeated
            seed=rng.randrange(1_000_000),
        )
        # draws the page and saves the picture and text under the same name
        image, transcript = render_page(pick_text(letters, rng), spec)
        name = f"{split}-{i:04d}"
        image.save(out / "images" / f"{name}.jpg", quality=rng.randint(62, 92))
        (out / "truth" / f"{name}.txt").write_text(transcript, encoding="utf-8")
        # records each page's settings and saves the list for the whole set
        meta.append({"id": name, **spec.__dict__})
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


# reads the choices for the new pages and starts making them
def main() -> None:
    # checks where to save the pages, how many to make and which starting number to use
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    # checks the writing style and whether the pages are for training or checking
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--style", choices=["mixed", "handwriting", "typewriter"], default="mixed")
    args = parser.parse_args()
    # makes the pages with these choices
    generate(args.out, args.n, args.seed, args.split, args.style)


# starts making pages when this file is run directly
if __name__ == "__main__":
    main()
