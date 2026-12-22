import random

import numpy as np
import pytest
from PIL import Image

from honmono.core.lanes import Lane
from honmono.core.outputs import OutputError, validate
from honmono.media import damage
from honmono.media.preprocess import (
    ImagePrep,
    PreprocessError,
    geometry,
    load_image,
    parse_preprocessing,
    transform_mask,
    untransform_mask,
)
from honmono.scoring.metrics import mask_iou


def _picture(path, w=120, h=80):
    pixels = np.zeros((h, w, 3), dtype=np.uint8)
    pixels[:, : w // 2] = 255
    Image.fromarray(pixels).save(path)
    return path


def test_image_default_is_uint8_nchw(tmp_path):
    array, meta = load_image(_picture(tmp_path / "a.png"), ImagePrep(size=(32, 48)))
    assert array.dtype == np.uint8 and array.shape == (3, 32, 48)
    assert meta == {"width": 120, "height": 80}


def test_image_unit_scale_with_normalisation(tmp_path):
    prep = ImagePrep.parse({"size": [16, 16], "scale": "unit", "layout": "nhwc",
                            "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]})
    array, _ = load_image(_picture(tmp_path / "a.png"), prep)
    assert array.dtype == np.float32 and array.shape == (16, 16, 3)
    assert array.min() >= -1.0 and array.max() <= 1.0


def test_uint8_scale_refuses_mean_and_std():
    with pytest.raises(PreprocessError):
        ImagePrep.parse({"mean": [0.5, 0.5, 0.5]})


@pytest.mark.parametrize("fit", ["stretch", "center_crop", "letterbox"])
def test_geometry_always_lands_on_the_model_grid(fit):
    geo = geometry(1000, 300, (224, 160), fit)
    assert geo.out == (160, 224)


def test_true_mask_follows_the_same_crop_as_the_picture():
    mask = np.zeros((100, 200), bool)
    mask[:, :100] = True  # left half
    moved = transform_mask(mask, (100, 100), "center_crop")  # keeps the middle square
    assert moved.shape == (100, 100)
    assert moved[:, :50].all() and not moved[:, 50:].any()


def test_untransform_mask_restores_full_resolution():
    mask = np.zeros((120, 200), bool)
    mask[40:80, 60:140] = True
    size = (64, 64)
    for fit in ("stretch", "letterbox", "center_crop"):
        grid = transform_mask(mask, size, fit)
        back = untransform_mask(grid, 200, 120, size, fit)
        assert back.shape == mask.shape
        assert mask_iou(back, mask) > 0.85


def test_resize_key_centre_crops_a_page():
    prep = parse_preprocessing("scan", {"resize": [224, 224]})
    assert isinstance(prep, ImagePrep)
    assert prep.size == (224, 224) and prep.fit == "center_crop"


def test_outputs_are_validated():
    assert validate({"p_fake": 0.3}, Lane.SCAN).p_fake == 0.3
    for bad in ({"p_fake": 1.5}, {"p_fake": float("nan")}, {"p_fake": True}, {}):
        with pytest.raises(OutputError):
            validate(bad, Lane.SCAN)
    mask = validate({"p_fake": 1.0, "mask": np.ones((8, 8), np.float32)}, Lane.SCAN,
                    grid=(16, 16)).mask
    assert mask.shape == (16, 16) and mask.all()
    # Segments are not a document answer. A page is located with a mask.
    # Legacy A/V "segments" keys are ignored; pages locate with a mask.
    ignored = validate({"p_fake": 0.4, "segments": [[0, 1]]}, Lane.PHOTO)
    assert ignored.p_fake == 0.4 and ignored.mask is None


def test_image_damage_keeps_the_mask_aligned():
    img = Image.new("RGB", (200, 100), (10, 10, 10))
    mask = np.zeros((100, 200), bool)
    mask[10:40, 10:40] = True
    for name in damage.IMAGE_OPS:
        op = damage.Op(name, damage._image_params(name, random.Random(3)))
        out, out_mask = damage.damage_image(img, mask, [op])
        assert out_mask.shape == (out.height, out.width), name


def test_damage_chains_are_deterministic_and_label_free():
    a = damage.sample_chain(Lane.SCAN, random.Random(42))
    b = damage.sample_chain(Lane.SCAN, random.Random(42))
    assert a == b and 1 <= len(a) <= 3


def test_each_lane_draws_its_own_damage_family():
    scan = {op.name for op in damage.sample_chain(Lane.SCAN, random.Random(1), max_ops=8)}
    photo = {op.name for op in damage.sample_chain(Lane.PHOTO, random.Random(1), max_ops=8)}
    digital = {op.name for op in damage.sample_chain(Lane.DIGITAL, random.Random(1), max_ops=8)}
    assert "photocopy" in damage.FAMILIES[Lane.SCAN]
    assert "glare" in damage.FAMILIES[Lane.PHOTO]
    assert "screenshot" in damage.FAMILIES[Lane.DIGITAL]
    assert scan <= set(damage.FAMILIES[Lane.SCAN])
    assert photo <= set(damage.FAMILIES[Lane.PHOTO])
    assert digital <= set(damage.FAMILIES[Lane.DIGITAL])


def test_pdfium_scales_before_render(monkeypatch):
    """Scale is chosen from the page size so a huge MediaBox never lands in RAM (N5)."""
    import types

    from honmono.media import page as page_mod

    scales: list[float] = []
    size = (4000.0, 6000.0)

    class _Bitmap:
        def to_pil(self):
            w = max(1, int(size[0] * scales[-1]))
            h = max(1, int(size[1] * scales[-1]))
            return Image.new("RGB", (w, h), (255, 255, 255))

    class _Page:
        def get_size(self):
            return size

        def render(self, scale=1.0):
            scales.append(scale)
            return _Bitmap()

    class _Doc:
        def __len__(self):
            return 1

        def __getitem__(self, _i):
            return _Page()

    fake = types.SimpleNamespace(PdfDocument=lambda _data: _Doc())
    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", fake)
    image = page_mod._pdfium_page(b"%PDF-1.4", max_side=512)
    assert image is not None
    assert max(image.size) <= 512
    assert scales and scales[0] <= 512 / 6000.0 + 1e-9


def test_absurd_pdf_page_is_refused(monkeypatch):
    import types

    from honmono.media import page as page_mod

    class _Huge:
        def get_size(self):
            return (20000.0, 20000.0)

        def render(self, scale=1.0):
            raise AssertionError("must not render an absurd page")

    class _Doc:
        def __len__(self):
            return 1

        def __getitem__(self, _i):
            return _Huge()

    fake = types.SimpleNamespace(PdfDocument=lambda _data: _Doc())
    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", fake)
    with pytest.raises(page_mod.PdfTooLarge):
        page_mod._pdfium_page(b"%PDF-1.4", max_side=2048)
