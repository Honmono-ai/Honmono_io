"""PDFs and document vectors."""

from honmono.media.pdfdoc import document_vector, page_from_pdf

INVOICE = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
 /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj
4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
5 0 obj << /Length 44 >> stream
BT /F1 24 Tf 72 720 Td (INVOICE 100) Tj ET
endstream
endobj
trailer << /Root 1 0 R /Info << /Producer (Honmono) /Creator (Bank) >> >>
%%EOF
"""


def test_a_resaved_pdf_shows_a_second_eof_and_still_rasterises():
    image = page_from_pdf(INVOICE)
    original = document_vector(image, INVOICE)
    resaved = document_vector(image, INVOICE + b"\n%%EOF\n")
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert original[0] == 1.0
    assert original[8] == 1.0  # producer
    assert resaved[5] > original[5]
