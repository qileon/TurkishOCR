"""Sprint 3: build text lines from letters written by real people.

The letters come from the T-H-E Dataset: 200 people wrote every Turkish, Hungarian and English
letter by hand (https://github.com/bartosgaye/thedataset). Every letter is a small 28 x 28 picture.

To write a line we take each letter of the text from a real person and put the pictures side
by side. Every letter picture was stretched to the same box, so we give each letter its real
size again: "a" is small, "l" is tall, "g" goes below the line, "ö" has dots on top.
"""

# brings in tools to find, draw and resize letter pictures
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# finds the project folder and a handwriting font for numbers and signs
HERE = Path(__file__).resolve().parent
FONT = Path(r"C:\Windows\Fonts\Inkfree.ttf")  # for digits and signs, which the dataset does not have

# label numbers of the dataset (see data/people_letters/THE-README.md)
# lists the small and capital letters used in the pictures
LOWER = "abcdefghijklmnopqrstuvwxyzçğışöü"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÇĞİŞÖÜ"
# matches each letter to its number in the picture collection
LABEL = {c: i + 1 for i, c in enumerate(LOWER)}
LABEL.update({c: i + 40 for i, c in enumerate(UPPER[:26])})
LABEL.update({"Ç": 66, "Ğ": 67, "İ": 68, "Ş": 69, "Ö": 70, "Ü": 71})
LABEL.update({"I": 48})
# uses a similar letter when a vowel has a hat over it
SAME_AS = {"â": "a", "î": "i", "û": "u", "Â": "A", "Î": "İ", "Û": "U"}

# where each letter sits, in "small letter heights": (top, bottom), the line is at 0
# sets the heights for short letters, tall letters and letters with tails
SMALL = (1.0, 0.0)
TALL = (1.65, 0.0)
BELOW = (1.0, -0.65)
# sorts letters by how far they reach above or below the line
PLACE = {c: SMALL for c in "acemnorsuvwxzı"}
PLACE.update({c: TALL for c in "bdfhklt"})
PLACE.update({c: BELOW for c in "gpqy"})
# leaves room for dots and other marks on small and capital letters
PLACE.update({"i": (1.5, 0.0), "j": (1.5, -0.65), "ö": (1.5, 0.0), "ü": (1.5, 0.0),
              "ç": (1.0, -0.45), "ş": (1.0, -0.45), "ğ": (1.5, -0.65)})
PLACE.update({c: TALL for c in UPPER})
PLACE.update({"Ç": (1.65, -0.45), "Ş": (1.65, -0.45), "Ğ": (2.05, 0.0), "İ": (2.05, 0.0), "Ö": (2.05, 0.0), "Ü": (2.05, 0.0)})

# sets aside a place to keep the pictures for later use
_LETTERS = None


# reads the handwritten pictures and groups them by letter
def _load():
    """{label: list of letter pictures, ink = 1}, each cut to the ink."""
    # opens the saved pictures only the first time they are needed
    global _LETTERS
    if _LETTERS is None:
        data = np.load(HERE / "data" / "people_letters" / "letters.npz")
        images = np.unpackbits(data["images"], axis=-1)[..., :28]
        # finds the ink in each picture and skips blank pictures
        _LETTERS = {}
        for label, img in zip(data["labels"], images):
            ys, xs = np.nonzero(img)
            if len(ys):
                # cuts away empty edges and keeps the picture with others of the same letter
                _LETTERS.setdefault(int(label), []).append(img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1])
    return _LETTERS


# picks a picture for one letter and works out where it sits on the line
def _letter_picture(ch, x_height, rng):
    """Ink picture (1 = ink) of one letter and its (top, bottom) place."""
    # gets the pictures and checks for a similar letter to use
    letters = _load()
    ch = SAME_AS.get(ch, ch)
    # uses a small letter if the capital C or S with a mark below is missing
    if ch in "ÇŞ" and LABEL[ch] not in letters:  # the dataset has no capital Ç and Ş: use the small ones
        ch = ch.lower()
    # finds where the letter sits and picks one person's example
    if ch in LABEL and LABEL[ch] in letters:
        top, bottom = PLACE[ch]
        img = letters[LABEL[ch]][rng.randrange(len(letters[LABEL[ch]]))]
        # varies the height and width a little and keeps the letter from getting too wide
        height = max(int((top - bottom) * x_height * rng.uniform(0.9, 1.1)), 4)
        width = max(int(img.shape[1] * height / img.shape[0] * rng.uniform(0.8, 1.15)), 2)
        width = min(width, int(height * 1.6))
        # resizes the handwritten picture to fit the line
        pic = np.asarray(Image.fromarray(img * 255).resize((width, height), Image.BILINEAR), np.float32) / 255
        return pic, top, bottom
    # digits and signs: draw them with a handwriting font
    # measures the space needed to draw a missing letter, number or sign
    size = int(x_height * 1.9)
    font = ImageFont.truetype(str(FONT), size)
    box = font.getbbox(ch)
    w, h = max(box[2] - box[0], 1) + 2, max(box[3] - box[1], 1) + 2
    # draws the sign or letter in its own small picture
    layer = Image.new("L", (w, h), 0)
    ImageDraw.Draw(layer).text((-box[0] + 1, -box[1] + 1), ch, font=font, fill=255)
    pic = np.asarray(layer, np.float32) / 255
    # finds how far the picture reaches above and below the writing line
    ascent = font.getmetrics()[0]
    top = (ascent - box[1]) / x_height * 0.75
    return pic, top, top - h / x_height


# builds a line of dark handwriting on white paper from separate letter pictures
def people_line(text, rng):
    """One text line written with real people's letters. Returns a gray picture (paper 255, ink dark)."""
    # chooses the size of small letters and how close the letters sit
    x_height = rng.randint(14, 20)
    gap = rng.uniform(-0.15, 0.25)  # letters of one word: touching or a little apart
    pieces, x = [], 0
    # leaves a larger gap between words
    for ch in text:
        if ch == " ":
            x += int(x_height * rng.uniform(0.9, 1.6))
            continue
        # collects each picture and marks where the next letter should start
        pic, top, bottom = _letter_picture(ch, x_height, rng)
        pieces.append((x, top, pic))
        x += pic.shape[1] + int(x_height * (gap + rng.uniform(-0.08, 0.08)))
    # gives back a blank picture if there is nothing to draw
    if not pieces:
        return np.full((32, 32), 255, np.uint8)
    # leaves space around the writing and chooses where the letters will sit
    pad = x_height
    height = int(x_height * 3.4) + 2 * pad
    base = pad + int(x_height * 2.2)  # the line the letters sit on
    width = x + 2 * pad
    # starts with no ink and lets the line rise or fall slightly
    ink = np.zeros((height, width), np.float32)
    drift = rng.uniform(-0.04, 0.04)  # the line goes a little up or down
    # moves each letter a little and keeps it inside the picture
    for x0, top, pic in pieces:
        y0 = int(base - top * x_height + rng.uniform(-1.5, 1.5) + drift * x0)
        x0 += pad
        y0 = min(max(y0, 0), height - pic.shape[0])
        # keeps the darker ink where letters touch
        region = ink[y0: y0 + pic.shape[0], x0: x0 + pic.shape[1]]
        ink[y0: y0 + pic.shape[0], x0: x0 + pic.shape[1]] = np.maximum(region, pic[: region.shape[0], : region.shape[1]])
    # sometimes makes the strokes wider like a thick pen
    img = Image.fromarray((ink * 255).astype(np.uint8))
    if rng.random() < 0.4:  # thicker pen
        img = img.filter(ImageFilter.MaxFilter(3))
    # softens the edges and varies how dark the ink looks
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    ink = np.asarray(img, np.float32) / 255 * rng.uniform(0.6, 1.0)  # light or dark pen
    # trims the empty edges and leaves a small white border around the writing
    rows, cols = np.nonzero(ink > 0.1)
    ink = ink[max(rows.min() - 4, 0): rows.max() + 5, max(cols.min() - 6, 0): cols.max() + 7]
    return (255 - ink * 255).astype(np.uint8)
