#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "zarr>=2.16.0",
#     "fsspec>=2023.1.0",
#     "s3fs>=2023.1.0",
#     "matplotlib>=3.7.0",
#     "numpy>=1.24.0",
#     "pillow>=9.0.0",
# ]
# ///
"""Read a CT overview and a full-depth surface patch from PHerc0211.

Run with: uv run examples/zarr_volume_access.py --xy 480 96
"""

import argparse

import fsspec
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.patches import Rectangle
from PIL import Image

SCROLL = "s3://vesuvius-challenge-open-data/PHerc0211"
SCAN = f"{SCROLL}/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr"
SEGMENT = f"{SCROLL}/segments/20261028201525-crop1711-lines123-v9"
SOURCE = "9.362um-1.2m-113keV-volume-20250821151803"
SURFACE = f"{SEGMENT}/surface-volumes/{SOURCE}.zarr"
PREVIEW = (
    f"{SEGMENT}/ink-detection/downsampled/PHerc0211-20261028201525-{SOURCE}"
    "-20261128161652-reader-v4-tile384-stride192-ds8.jpg"
)
SCALE = 8  # This published ds8 preview is downsampled in the two surface axes.
SIZE = 32  # Width and height in preview pixels.


def read_patch(surface, preview, x, y):
    """Map a top-left preview pixel (x, y) to a [depth, row, column] patch."""
    height, width = preview.shape
    if surface.shape[1:] != (height * SCALE, width * SCALE):
        raise ValueError("Expected a ds8 preview matching the surface dimensions")
    if not (0 <= x <= width - SIZE and 0 <= y <= height - SIZE):
        raise ValueError(f"Choose x in 0..{width - SIZE} and y in 0..{height - SIZE}")
    row, col = y * SCALE, x * SCALE
    side = SIZE * SCALE
    return surface[:, row : row + side, col : col + side]


def plot_patch(preview, patch, x, y):
    fig = plt.figure(figsize=(10, 6), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    overview = fig.add_subplot(grid[0, :])
    overview.imshow(preview, cmap="gray", vmin=0, vmax=255)
    # Integer image coordinates are pixel centres.
    box = Rectangle(
        (x - 0.5, y - 0.5), SIZE, SIZE, fill=False, edgecolor="gold", linewidth=1.5
    )
    overview.add_patch(box)
    overview.set_title(f"PHerc0211   /   Reader v4 prediction   /   ds8 origin ({x}, {y})")
    crop = fig.add_subplot(grid[1, 0])
    crop.imshow(
        preview[y : y + SIZE, x : x + SIZE],
        cmap="gray", vmin=0, vmax=255, interpolation="nearest",
    )
    crop.set_title("Prediction")
    crop.set_axis_off()
    for col, depth in enumerate((7, 14, 21), start=1):
        ax = fig.add_subplot(grid[1, col])
        ax.imshow(patch[depth], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Surface layer {depth}")
        ax.set_axis_off()
    fig.savefig("surface_layer.png", dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xy", type=int, nargs=2, default=(480, 96), metavar=("X", "Y"),
        help="Top-left pixel of a 32 by 32 window on the ds8 prediction",
    )
    parser.add_argument("--no-show", action="store_true", help="Only save the files")
    args = parser.parse_args()
    x, y = args.xy
    s3 = fsspec.filesystem("s3", anon=True)
    with s3.open(PREVIEW, "rb") as stream:
        preview = np.asarray(Image.open(stream).convert("L"))
    surface = zarr.open_array(s3.get_mapper(f"{SURFACE}/0"), mode="r")
    try:
        patch = read_patch(surface, preview, x, y)
    except ValueError as exc:
        parser.error(str(exc))

    blank = np.count_nonzero(~patch.any(axis=0))
    if blank:
        print(f"Note: {blank} pixels are zero at every depth. These may be fill or padding.")
    np.save("surface_patch.npy", patch)
    print(f"Saved surface_patch.npy {patch.shape} {patch.dtype} at ds8 ({x}, {y})")
    plot_patch(preview, patch, x, y)

    # The scan is in scanner coordinates. This overview is not a registration
    # of the selected surface patch to a particular CT slice.
    root = zarr.open_group(s3.get_mapper(SCAN), mode="r")
    for level in ("0", "1", "5"):
        print(f"Level {level} shape: {root[level].shape}")
    volume = root["5"]
    z = volume.shape[0] // 2
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.imshow(volume[z, :, :], cmap="gray")
    ax.set_title(f"PHerc0211   /   CT level 5   /   slice {z}")
    ax.set_axis_off()
    fig.savefig("volume_slice.png", dpi=150)
    print("Saved surface_layer.png and volume_slice.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
