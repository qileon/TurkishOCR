<p align="center">
  <a href="https://github.com/qileon/TurkishOCR/releases/latest/download/TurkishOCR-Setup.exe">
    <img src="assets/icon.png" alt="Download TurkishOCR" width="140"/>
  </a>
</p>

<p align="center">
  <b>Click the icon to download (Windows)</b><br><sub>Run TurkishOCR-Setup.exe to install the app. It works offline.</sub>
</p>

---

# TurkishOCR

A Windows app that reads Turkish handwriting. Drop a photo or scan of a hand-written letter or note,
and the text appears next to it, ready to copy or save. Everything runs on your own computer: nothing is
uploaded anywhere.

**On lines of handwriting it never saw, it reads 53% of the words right. Tesseract reads 3%.**

<p align="center">
  <img src="assets/demo.gif" alt="TurkishOCR reading a page of Atatürk's 1931 letter" width="800"/>
</p>

The reader is a small neural network I designed and trained myself. No ready-made OCR is used inside it.

---

## About the Project

Old letters, notebooks and family papers in Turkish are often only on paper. Typing them out by hand takes a
long time, and the well-known OCR tools are made for printed text: on Turkish handwriting they get most words
wrong.

So I built my own reader for Turkish handwriting and trained it on real hand-written Turkish, from Atatürk's
1931 letter to everyday school notes from many different people.

---

## Features

- Drag and drop a JPG, PNG, WEBP or PDF
- The whole page is read at once, the text comes back as paragraphs
- Copy the text or save it as a .txt file
- Shadows removed and tilted pages turned straight automatically
- Works offline, nothing leaves your computer

---

## How It Reads a Page

1. **Clean**: the paper becomes white, the ink dark, and a tilted page is turned straight.
2. **Find the lines**: the page is cut where there is almost no ink between two lines.
3. **Read**: a CRNN reads every line. Convolution layers find the shapes of the letters, a bidirectional
   LSTM reads them in order, and CTC turns that into text.
4. **Correct**: a beam search keeps several possible readings and picks the one that looks most like real
   Turkish, using a language model and a dictionary of about 91,000 words.
5. **Join**: the lines become paragraphs again, and words broken with a hyphen are joined.

Reading with several networks together (an ensemble) was also tested. The newest network alone was as good
and faster, so the app uses one.

---

## Results

Measured on hand-written lines the network never saw while training: 39 lines of Atatürk's letter and 180
lines of other people's notes from TurkishOCR-Bench.

"Right" is 100% minus the error rate. One wrong letter makes the whole word wrong. Missing words and words
that are not on the page count as errors too, so a reader with more errors than words gets 0%. Capital and
small letters count as the same.

<p align="center">
  <img src="assets/results.png" alt="Words read right on other people's notes: Tesseract 3%, EasyOCR 7%, Qwen2.5-VL 35%, TurkishOCR 53%" width="700"/>
</p>

| Reader | Atatürk's letter: characters | Atatürk's letter: words | Other people's notes: characters | Other people's notes: words |
|---|---|---|---|---|
| Tesseract (Turkish) | 16% | 0% | 66% | 3% |
| EasyOCR (Turkish) | 22% | 0% | 64% | 7% |
| Qwen2.5-VL 3B (3 billion parameters) | 45% | 0% | 71% | 35% |
| **TurkishOCR (1.2 million parameters)** | **87%** | **56%** | **86%** | **53%** |

TurkishOCR is about 2,500 times smaller than Qwen2.5-VL and runs on an ordinary laptop.

The table is about single lines. On four whole pages of Atatürk's letter, where the app also has to find the
lines, it read 78% of the characters and 40% of the words right. The weakest page is one where the lines
touch each other.

---

## Progress

The same test on other people's notes, for different versions of the network:

| Version | Real lines in training | Characters right | Words right |
|---|---|---|---|
| First network (drawn lines only) | 0 | 57% | 12% |
| v4 | 565 | 71% | 32% |
| v13 | 2,565 | 83% | 48% |
| v18b | 5,848 | 84% | 50% |
| **v20 (in the app)** | **8,681** | **86%** | **53%** |

More real handwriting from more people helped the most.

---

## How It Was Trained

- **Real handwriting from many people.** 8,681 lines from real Turkish pages: Atatürk's 1931 letter and other
  old documents, letters, poems and school notes. Nearly all are hand-written; 31 come from two typewritten
  letters. The text of Atatürk's letter comes from Turkish Wikisource. Most other lines were written out from
  the pictures by AI helpers. The last 2,836 were kept only when they were close to what my own network read.
  The pictures are not in this repository.
- **Data augmentation.** Most of the time a line is changed a little before the network sees it: slant, tilt,
  stretch, wavy lines, pen thickness, blur, light. So it learns the letters, not the pictures.
- **Step by step.** Each version learns on top of an earlier one. The first one learned only from lines the
  computer drew with handwriting and typewriter fonts. Since then about four lines in five are real. The rest
  are still drawn, now also with single letters written by 200 people.
- **Separate check and test lines.** While a network trains, pages kept out of the training decide which state
  of it is saved. The results above come from other lines, and no network in these tables was trained on them.
- **Language model and dictionary.** Nutuk, Atatürk's speeches, the 1931 history books, the training pages of
  the 1931 letter and 8,000 Turkish Wikipedia articles. Sentences from the test pages are kept out.
- **Hardware.** One laptop: the first versions on its processor, the later ones on its graphics card (RTX
  3060, 6 GB).

What did not help: 64-pixel lines instead of 32, reading each line several times with a thinner and thicker
pen, and a shortest-path line cutter.

---

## Limits

- On new handwriting about half of the words still have at least one wrong letter, and more on pages where the
  lines are hard to separate. Check the text before you use it.
- Lines that touch each other or are very slanted can be cut in the wrong place.
- Page numbers and notes in the corners can end up in the text.
- It reads Turkish in the Latin alphabet, not Ottoman Turkish.

---

## Sources

- Atatürk's 1931 letter and other old documents: Wikimedia Commons (public domain or CC0, two pictures
  CC BY-SA 4.0). The text of the letter: Turkish Wikisource (CC BY-SA 4.0).
- Test lines from other people's notes: the handwriting pages of
  [TurkishOCR-Bench](https://huggingface.co/datasets/moganai/TurkishOCR-Bench), used only for testing.
- Single letters written by 200 people: the [T-H-E Dataset](https://github.com/bartosgaye/thedataset)
  (G. Ediboğlu Bartos, Y. Hoscan, A. Kauer and É. Hajnal, Acta Polytechnica Hungarica, 2020).
- Language model text: Nutuk, Atatürk's speeches and the 1931 Tarih books (public domain, Turkish Wikisource),
  Turkish Wikipedia (CC BY-SA 4.0).
- Checking whether a word is real Turkish, with its endings: the open-source zeyrek library.

---

## License

The code is free to use, change and share under the [MIT License](LICENSE).
The texts and data sets listed under Sources keep their own licenses.
