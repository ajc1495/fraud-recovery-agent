"""Reading a screenshot: local OCR, with each line's place on the image.

The victim's screenshots are read on this machine with RapidOCR (PaddleOCR's models run through
ONNX on the CPU), never sent away: they can show an OTP message, a balance and payments that have
nothing to do with the fraud (decision 68). The text, not the image, is what the rest of the app
reads, so every value it finds can be checked against what the image really says (evidence.py).

An image is checked before it is opened (size, format, pixels: a small file can unpack into a
huge image), and what is kept is a copy: upright, without metadata such as where a photo was
taken, and with the lines that held a secret blacked out.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from fraud_recovery.evidence import clean

MAX_BYTES = 20_000_000
MAX_PIXELS = 40_000_000  # a phone screenshot has 2 to 4 million
FORMATS = frozenset({"PNG", "JPEG", "WEBP"})
LOW_SCORE = 0.90  # a line read with less confidence is shown to the victim as unclear


class ImageRefused(ValueError):
    """The file isn't a screenshot the app reads; the message says why, for the victim."""


@dataclass(frozen=True)
class Line:
    """One line of text as OCR found it, with its box (left, top, right, bottom)."""

    text: str
    box: tuple[int, int, int, int]
    score: float


OCR = Callable[[np.ndarray], list[Line]]


@dataclass(frozen=True)
class Screen:
    """What a screenshot says: its rows (lines side by side, joined), grouped into blocks by
    the gaps between them, and the masked text of each block."""

    rows: tuple[tuple[Line, ...], ...]
    blocks: tuple[tuple[int, ...], ...]  # the rows of each block, by number
    texts: tuple[str, ...]  # each block's text, masked: no secret, full account numbers cut
    secret_rows: frozenset[int]  # rows that held a secret: blacked out in the copy
    unclear: tuple[str, ...]  # rows read with low confidence


def load_image(path: Path) -> Image.Image:
    """The screenshot, upright and as plain RGB pixels, after checks a hostile file can't pass."""
    try:
        size = path.stat().st_size
    except OSError:
        raise ImageRefused(f"there is no file at {path}") from None
    if size > MAX_BYTES:
        raise ImageRefused(f"the file is {size // 1_000_000} MB; a screenshot is under 20 MB")
    try:
        with Image.open(path) as image:
            if image.format not in FORMATS:
                raise ImageRefused(f"it is a {image.format} file: send a PNG or JPEG screenshot")
            width, height = image.size
            if width * height > MAX_PIXELS:
                raise ImageRefused(f"the image is {width}x{height} pixels, too large to read")
            image.load()
            upright = ImageOps.exif_transpose(image)
            # A new image from the pixels alone: no EXIF (a photo's location), no other metadata.
            return Image.fromarray(np.asarray(upright.convert("RGB")))
    except ImageRefused:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageRefused(f"it can't be read as an image ({type(exc).__name__})") from None


def read_screen(image: Image.Image, ocr: OCR) -> Screen:
    lines = ocr(np.asarray(image))
    rows = _rows(lines)
    blocks = _blocks(rows)
    texts, secret = _masked(rows, blocks)
    unclear = tuple(
        " ".join(line.text for line in row)
        for row in rows
        if any(line.score < LOW_SCORE for line in row)
    )
    return Screen(tuple(rows), blocks, texts, secret, unclear)


def blacked_out(image: Image.Image, screen: Screen) -> Image.Image:
    """A copy with every row that held a secret painted over."""
    copy = image.copy()
    draw = ImageDraw.Draw(copy)
    for number in screen.secret_rows:
        for line in screen.rows[number]:
            left, top, right, bottom = line.box
            pad = max(2, (bottom - top) // 5)
            draw.rectangle((left - pad, top - pad, right + pad, bottom + pad), fill="black")
    return copy


# ------------------------------------------------------------------ the OCR engine


@cache
def rapid_ocr() -> OCR:
    """RapidOCR with the models in its own package, named one by one: given a path, it never
    downloads anything (without one it fetches a missing model from the internet). Its angle
    classifier is off, because screenshots are upright: that saves time on every image."""
    from rapidocr import RapidOCR  # slow to import: only when a screenshot is read

    models = files("rapidocr").joinpath("models")
    engine = RapidOCR(
        params={
            "Global.use_cls": False,
            "Global.log_level": "warning",
            "Det.model_path": str(models.joinpath("PP-OCRv6_det_small.onnx")),
            "Rec.model_path": str(models.joinpath("PP-OCRv6_rec_small.onnx")),
            "Cls.model_path": str(models.joinpath("ch_ppocr_mobile_v2.0_cls_mobile.onnx")),
        }
    )

    def read(pixels: np.ndarray) -> list[Line]:
        result = engine(pixels)
        if result.boxes is None or result.txts is None or result.scores is None:
            return []
        found = []
        for points, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            xs, ys = [int(p[0]) for p in points], [int(p[1]) for p in points]
            found.append(Line(text, (min(xs), min(ys), max(xs), max(ys)), float(score)))
        return found

    return read


# ------------------------------------------------------------------ layout


def _rows(lines: Sequence[Line]) -> list[tuple[Line, ...]]:
    """Lines side by side (a label on the left, its value on the right) form one row, left to
    right; rows go top to bottom."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda line: (line.box[1], line.box[0])):
        middle = (line.box[1] + line.box[3]) / 2
        for row in rows:
            top, bottom = row[0].box[1], row[0].box[3]
            if top <= middle <= bottom:
                row.append(line)
                break
        else:
            rows.append([line])
    return [tuple(sorted(row, key=lambda line: line.box[0])) for row in rows]


def _blocks(rows: Sequence[tuple[Line, ...]]) -> tuple[tuple[int, ...], ...]:
    """Rows close together form a block (one SMS, one part of a receipt). A block ends where the
    gap to the next row is more than one row's height."""
    if not rows:
        return ()
    height = median(row[0].box[3] - row[0].box[1] for row in rows) or 1
    blocks: list[list[int]] = [[0]]
    for number in range(1, len(rows)):
        gap = rows[number][0].box[1] - max(line.box[3] for line in rows[number - 1])
        if gap > height:
            blocks.append([])
        blocks[-1].append(number)
    return tuple(tuple(block) for block in blocks)


def _masked(
    rows: Sequence[tuple[Line, ...]], blocks: Sequence[tuple[int, ...]]
) -> tuple[tuple[str, ...], frozenset[int]]:
    """Each block's text with secrets masked, and the rows they were on. The whole block is
    masked at once, because a secret can sit on the row below its keyword ("Your OTP is" /
    "482913"); a row that changed is a row to black out."""
    texts, secret = [], set()
    for block in blocks:
        plain = [" ".join(line.text for line in rows[number]) for number in block]
        masked = clean("\n".join(plain))
        parts = masked.split("\n")
        if len(parts) != len(plain):  # a secret ran over two rows: black out every row with digits
            secret.update(n for n, text in zip(block, plain, strict=True) if re.search(r"\d", text))
        else:
            secret.update(n for n, old, new in zip(block, plain, parts, strict=True) if old != new)
        texts.append(masked)
    return tuple(texts), frozenset(secret)
