"""Reading screenshots (ocr.py): the checks before an image is opened, the layout, the masking
and the blacked-out copy, with a fake OCR; then once with the real one."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from fraud_recovery import ocr
from fraud_recovery.ocr import ImageRefused, Line, blacked_out, load_image, read_screen


def save(tmp_path, image: Image.Image, name="shot.png", **options):
    path = tmp_path / name
    image.save(path, **options)
    return path


def white(width=200, height=100) -> Image.Image:
    return Image.new("RGB", (width, height), "white")


# ------------------------------------------------------------------ checks before opening


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ImageRefused, match="there is no file"):
        load_image(tmp_path / "none.png")


def test_a_file_too_large_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    path = save(tmp_path, white())
    monkeypatch.setattr(ocr, "MAX_BYTES", 10)
    with pytest.raises(ImageRefused, match="a screenshot is under 20 MB"):
        load_image(path)


def test_only_screenshot_formats_are_read(tmp_path):
    path = save(tmp_path, white(), "shot.gif")
    with pytest.raises(ImageRefused, match="it is a GIF file"):
        load_image(path)


def test_too_many_pixels_are_refused_before_they_are_loaded(tmp_path, monkeypatch):
    path = save(tmp_path, white(200, 100))
    monkeypatch.setattr(ocr, "MAX_PIXELS", 200 * 100 - 1)
    with pytest.raises(ImageRefused, match="200x100 pixels, too large"):
        load_image(path)


def test_a_decompression_bomb_is_refused(tmp_path, monkeypatch):
    path = save(tmp_path, white(200, 100))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # Pillow refuses over twice this
    with pytest.raises(ImageRefused, match="DecompressionBombError"):
        load_image(path)


def test_a_file_that_is_not_an_image_is_refused(tmp_path):
    path = tmp_path / "shot.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n not really")
    with pytest.raises(ImageRefused, match="can't be read as an image"):
        load_image(path)


def test_metadata_is_dropped_and_the_photo_turned_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: turn 90 degrees to show it upright
    exif[0x010F] = "PhoneMaker"  # the camera's maker: metadata that must not be kept
    path = save(tmp_path, white(200, 100), "photo.jpg", exif=exif)
    loaded = load_image(path)
    assert loaded.size == (100, 200)
    assert loaded.mode == "RGB"
    assert not loaded.info and not loaded.getexif()


# ------------------------------------------------------------------ layout, with a fake OCR


def fake(*lines: tuple[str, tuple[int, int, int, int]], score=0.99):
    def read(_: np.ndarray) -> list[Line]:
        return [Line(text, box, score) for text, box in lines]

    return read


def test_lines_side_by_side_form_one_row_left_to_right():
    screen = read_screen(
        white(),
        fake(("612345678901", (300, 10, 500, 40)), ("UTR:", (10, 12, 80, 38))),
    )
    assert screen.texts == ("UTR: 612345678901",)


def test_a_gap_taller_than_a_row_starts_a_new_block():
    screen = read_screen(
        white(),
        fake(
            ("Rs 500 debited", (10, 10, 200, 40)),
            ("on 26-12-26", (10, 45, 200, 75)),
            ("Rs 700 debited", (10, 200, 200, 230)),
        ),
    )
    assert screen.blocks == ((0, 1), (2,))
    assert screen.texts == ("Rs 500 debited\non 26-12-26", "Rs 700 debited")


def test_no_text_gives_an_empty_screen():
    screen = read_screen(white(), fake())
    assert (screen.rows, screen.blocks, screen.texts) == ((), (), ())


def test_a_secret_on_the_row_below_its_keyword_is_found():
    screen = read_screen(
        white(),
        fake(("Your OTP is", (10, 10, 200, 40)), ("482913", (10, 45, 120, 75))),
    )
    assert "482913" not in screen.texts[0]
    assert screen.secret_rows == {1}


def test_a_full_account_number_row_is_blacked_out_too():
    screen = read_screen(white(), fake(("debited from A/c 1234567890", (10, 10, 300, 40))))
    assert screen.texts == ("debited from A/c XX7890",)
    assert screen.secret_rows == {0}


def test_when_masking_joins_rows_every_row_with_digits_is_blacked_out(monkeypatch):
    # No pattern spans a line break today, so this is a safety net for a future one: told which
    # rows changed no more, black out all that could hold a secret.
    monkeypatch.setattr(ocr, "clean", lambda text: text.replace("\n", " "))
    screen = read_screen(
        white(),
        fake(
            ("Rs 500 debited", (10, 10, 200, 40)),
            ("Hello there", (10, 45, 200, 75)),
            ("Ref 612345678901", (10, 80, 200, 110)),
        ),
    )
    assert screen.secret_rows == {0, 2}


def test_low_confidence_rows_are_reported():
    screen = read_screen(white(), fake(("Rs 5O0", (10, 10, 100, 40)), score=0.5))
    assert screen.unclear == ("Rs 5O0",)


def test_the_copy_blacks_out_secret_rows_and_nothing_else():
    image = white(300, 120)
    screen = read_screen(
        image,
        fake(("Your OTP is 482913", (10, 10, 200, 40)), ("Rs 500 debited", (10, 80, 200, 110))),
    )
    copy = np.asarray(blacked_out(image, screen))
    assert (copy[15:35, 20:190] == 0).all()  # the OTP row
    assert (copy[5, 5] == 0).all()  # and a little around it: glyph edges spill past a box
    assert (copy[85:105, 20:190] == 255).all()  # the payment row is kept
    assert (np.asarray(image) == 255).all()  # the image itself is untouched


# ------------------------------------------------------------------ the real OCR


def test_the_real_ocr_reads_a_payment_and_never_downloads(monkeypatch):
    pytest.importorskip("rapidocr")
    from rapidocr.utils import download_file

    def refuse(*_, **__):
        raise AssertionError("RapidOCR tried to download something")

    monkeypatch.setattr(download_file.DownloadFile, "run", classmethod(refuse))
    ocr.rapid_ocr.cache_clear()
    font = ImageFont.load_default(size=36)
    image = white(1000, 400)
    draw = ImageDraw.Draw(image)
    draw.text((40, 40), "Rs.700.00 debited from A/c XX6789", fill="black", font=font)
    draw.text((40, 90), "on 26-12-26 UPI Ref 612345678902", fill="black", font=font)
    draw.text((40, 250), "Your OTP is 482913. Do not share.", fill="black", font=font)
    screen = read_screen(image, ocr.rapid_ocr())
    ocr.rapid_ocr.cache_clear()  # the next caller builds its own, without the patch
    assert screen.texts == (
        "Rs.700.00 debited from A/c XX6789\non 26-12-26 UPI Ref 612345678902",
        "Your OTP is [secret removed]. Do not share.",
    )
    assert screen.secret_rows == {2}
