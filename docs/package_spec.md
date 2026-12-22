# Detector package, version 1

A package is what a miner submits, what every validator runs, and what the owner can host. The version is part of `MECHANISM_VERSION`.

Code: `honmono/core/package.py`, `honmono/media/preprocess.py`, `honmono/core/outputs.py`, `honmono/sandbox/worker.py`.

## Layout

One Hugging Face repository at one git revision, one folder per lane:

```text
scan/                       any subset of scan/, photo/, digital/
  model_config.yaml
  model.py                  load_model(weights_path, config) -> detector
  model.safetensors
  *.py, *.json, *.yaml      optional helpers
photo/
digital/
```

Only files inside lane folders are hashed and downloaded. README files and hidden files are ignored.

| Rule | Value |
|---|---|
| Allowed types | `.py .yaml .yml .json .txt .md .safetensors` |
| Refused | `.bin .pt .pth .pkl .onnx` and every other type |
| Files per lane | at most 64 |
| Folder size | 512 MiB in every lane |

The digest is the sha256 of a sorted listing of `path`, file sha256, and size. The first 32 hex characters go on chain. `honmono miner hash` prints it.

## model_config.yaml

```yaml
name: my-scan-detector
version: "1.2.0"
lane: scan                      # scan | photo | digital; must match the folder
dtype: float32                  # float32 only
preprocessing:
  size: [512, 512]
  fit: letterbox                # letterbox | stretch | center_crop
```

`modality` is accepted as another name for `lane`. `preprocessing.resize: [224, 224]` is read as `size` with `fit: center_crop`, for a plain classifier you did not rewrite.

## What the model sees

The validator decodes the page. Model code never opens the file.

| Key | Values | Default |
|---|---|---|
| `size` | `[height, width]`, 16 to 2048 | `[224, 224]` |
| `fit` | `letterbox`, `stretch`, `center_crop` | `letterbox` |
| `interpolation` | `nearest`, `bilinear`, `bicubic`, `lanczos` | `bilinear` |
| `layout` | `nchw`, `nhwc` | `nchw` |
| `scale` | `uint8`, `unit` (0..1), `byte` (0..255 float) | `uint8` |
| `mean`, `std` | three floats, only with `unit` or `byte` | none |

`batch["inputs"]` is `[B, 3, H, W]` by default, dtype uint8. `batch["structure"]` is `[B, 16]`, float32: PDF counts (page, text, fonts, images, extra `%%EOF`, JavaScript, form, producer, creator) and image stats. Validators send one page per call, so `B = 1`. Cast and normalise on the CPU. The whole page is letterboxed unless the config says otherwise.

Prefer 512 on a side for text. The speed limit is the constraint, not this spec.

## Interface

```python
def load_model(weights_path: str, config: dict):
    return Detector(...)

class Detector:
    def predict(self, batch: dict) -> list[dict]:
        ...
```

| Key | Rule |
|---|---|
| `p_fake` | float in [0, 1], required |
| `mask` | `H × W` in [0, 1], on the input grid, optional |
| `source` | family name or `"unknown"`, optional, worth 10% of the lane score |

A torch module that returns class logits is wrapped. Class 0 is genuine, and `p_fake = 1 - p(genuine)`. A single logit is passed through a sigmoid. That path returns no mask, so location stays 0.

## What code may do

Allowed imports: the computation modules of the standard library, `numpy`, `scipy`, `torch`, `torchvision`, `timm`, `einops`, `safetensors`, `transformers`, `PIL`, and your own `.py` files. The sandbox hides every GPU and runs one thread.

Refused: `eval`, `exec`, `compile`, `open`, introspection of `__subclasses__` and frames, `torch.load`, `torch.hub`, `np.load`, `allow_pickle=True`, `trust_remote_code=True`, `weights_only=False`. No network and no processes. No writes outside `/tmp`.

`honmono miner check` prints the line a validator would refuse.
