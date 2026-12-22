"""The checks that keep a hostile package or a hostile PDF from growing without a bound."""

import json
import struct
import zlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from honmono.core.lanes import Lane
from honmono.core.outputs import OutputError, validate
from honmono.media.pdfdoc import document_vector, page_from_pdf
from honmono.sandbox.policy import inside_package
from honmono.sandbox.protocol import MAX_BLOB, ProtocolError, read_frame


def test_a_lookalike_directory_is_outside_the_package(tmp_path):
    package = tmp_path / "package"
    lookalike = tmp_path / "package-evil"
    package.mkdir()
    lookalike.mkdir()
    own = package / "model.py"
    other = lookalike / "model.py"
    own.write_text("x")
    other.write_text("x")
    assert inside_package(str(own), str(package))
    assert not inside_package(str(other), str(package))
    assert not inside_package("", str(package))


def test_a_reply_larger_than_a_page_is_refused_before_it_is_read():
    claimed = MAX_BLOB + 1
    header = json.dumps({
        "type": "result",
        "blobs": [{"name": "mask", "dtype": "uint8", "shape": [claimed], "nbytes": claimed}],
    }).encode()
    stream = BytesIO(struct.pack(">I", len(header)) + header)
    with pytest.raises(ProtocolError):
        read_frame(stream)
    assert stream.tell() == 4 + len(header)


def test_a_mask_bigger_than_a_page_is_not_scored():
    with pytest.raises(OutputError, match="larger than a page"):
        validate({"p_fake": 0.5, "mask": np.ones((5000, 8), dtype=np.uint8)}, Lane.SCAN)


def test_a_flate_bomb_is_dropped_and_a_small_stream_is_kept():
    bomb = zlib.compress(b"A" * (9 * 1024 * 1024))
    hostile = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /Length " + str(len(bomb)).encode()
        + b" >> stream\n" + bomb + b"\nendstream\nendobj\n%%EOF\n"
    )
    page = page_from_pdf(hostile)
    assert max(page.size) <= 2048
    assert document_vector(page, hostile)[2] == 0.0

    hello = zlib.compress(b"(HELLO INVOICE)")
    honest = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /Length " + str(len(hello)).encode()
        + b" >> stream\n" + hello + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert document_vector(Image.new("RGB", (32, 32)), honest)[2] > 0.0
