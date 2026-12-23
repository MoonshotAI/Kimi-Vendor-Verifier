"""Offline OCRBench image conversion checks."""

import base64
import io

from PIL import Image

from ocr_bench import pil_to_data_url


def test_path_backed_image_with_null_bytes(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (12, 8), "white").save(path)

    url = pil_to_data_url({"path": str(path), "bytes": None})

    prefix, encoded = url.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        image.load()
        assert image.format == "JPEG"
        assert image.size == (12, 8)


def test_embedded_bytes_take_precedence_over_path(tmp_path):
    data = io.BytesIO()
    Image.new("RGBA", (8, 12), "red").save(data, format="PNG")

    url = pil_to_data_url({"path": str(tmp_path / "missing.png"), "bytes": data.getvalue()})

    assert url == pil_to_data_url({"bytes": data.getvalue()})
