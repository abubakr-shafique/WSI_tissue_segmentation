# H&E Slide Tissue Segmentation

A command-line tool for segmenting tissue regions in H&E-stained whole-slide images (WSI, `.svs` format). Generates a low-resolution thumbnail and a corresponding binary tissue/background mask for every slide in a directory.

Two segmentation methods are supported:

| Method | `--seg_method` | Description |
|---|---|---|
| Otsu thresholding | `OTSU` | Classic Otsu binarization on the grayscale, Gaussian-blurred thumbnail. Fast, no deep learning required. |
| U-Net (deep learning) | `UNET` | Patch-wise segmentation with a MobileNet U-Net (via [segmentation-models](https://github.com/qubvel/segmentation_models)). Requires pretrained model weights. |

## Outputs

For each slide `slide_name.svs`, the tool writes:

- `thumbnails/slide_name_thumb.jpg` — RGB thumbnail of the slide (saved for every processed slide)
- `tissue_mask_<METHOD>/slide_name_mask.png` — binary mask (255 = tissue, 0 = background), aligned with the thumbnail

Slides whose mask already exists are **skipped**, so the script can be safely re-run to resume an interrupted batch.

## Installation

### 1. System dependency: OpenSlide

OpenSlide is a C library required by the `openslide-python` binding (Python wheels do not bundle it):

```bash
# Ubuntu / Debian
sudo apt-get install openslide-tools

# macOS (Homebrew)
brew install openslide

# Windows
# Download the binaries from https://openslide.org/download/
# and add the `bin` folder to your PATH.
```

### 2. Python environment

Python 3.8–3.10 is recommended (TensorFlow 2.x requirement):

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. U-Net weights (only for `--seg_method UNET`)

Place the pretrained weights file at:

```
./UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5
```

or point `--UNET_weights` to wherever the file is located.

## Usage

```bash
python HE_slide_tissue_segmentation.py \
    --data_dir /path/to/slides \
    --output_dir /path/to/outputs \
    --seg_method OTSU \
    --color_norm False \
    --thumbnail_size 1024
```

Minimal run with defaults:

```bash
python HE_slide_tissue_segmentation.py --data_dir /path/to/slides
```

### Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--data_dir` | str | `""` | Directory containing `.svs` whole-slide images. **Required.** |
| `--output_dir` | str | current directory | Root directory for the `thumbnails/` and `tissue_mask_<METHOD>/` outputs. |
| `--seg_method` | str | `OTSU` | Segmentation method: `OTSU` or `UNET`. |
| `--UNET_weights` | str | `./UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5` | Path to the `.h5` U-Net weight file. |
| `--color_norm` | str | `False` | `True` / `False`. Apply CLAHE contrast enhancement (on the L channel of the Lab image) before segmentation. |
| `--thumbnail_size` | int | `1024` | Maximum thumbnail dimension (pixels). |
| `--seed` | int | `8` | Random seed for reproducibility. |

### Examples

Fast classical segmentation:

```bash
python HE_slide_tissue_segmentation.py \
    --data_dir ./data/slides \
    --output_dir ./results \
    --seg_method OTSU
```

Deep-learning segmentation with contrast enhancement:

```bash
python HE_slide_tissue_segmentation.py \
    --data_dir ./data/slides \
    --output_dir ./results \
    --seg_method UNET \
    --UNET_weights ./UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5 \
    --color_norm True
```

## How it works

1. **Thumbnail extraction** — openslide reads a `thumbnail_size` x `thumbnail_size` RGB thumbnail of each `.svs` slide.
2. **Optional color normalization** — CLAHE is applied to the lightness channel (Lab color space) to enhance contrast.
3. **Segmentation**:
   - **OTSU** — grayscale conversion, 5x5 Gaussian blur, then Otsu thresholding; the mask is inverted so tissue = 255.
   - **UNET** — the thumbnail is padded to a multiple of 256, split into 256 px patches, each padded with context up to 1024 px (the network input size) to improve border quality. The MobileNet U-Net predicts each patch; patches are mosaicked back together, then binarized with Otsu thresholding on the probability map.
4. **Saving** — the thumbnail and the binary mask are written as JPEG and PNG respectively.

## Notes

- Only `.svs` files in `--data_dir` are processed (see the `extensions` list in the script to add other formats).
- The U-Net path loads TensorFlow and the model weights at import time even when `--seg_method OTSU` is used; ensure the weights file path is valid or adjust the script if you run OTSU only.
- GPU is used automatically if TensorFlow detects one.

## Requirements

See `requirements.txt`. Core dependencies: `openslide-python`, `opencv-python`, `tensorflow`, `segmentation-models`, `scikit-image`, `Pillow`, `numpy`, `tqdm`.
