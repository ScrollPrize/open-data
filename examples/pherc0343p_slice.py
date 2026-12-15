#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["botocore>=1.31", "numpy>=1.24", "matplotlib>=3.7"]
# ///
"""Read one full-resolution XY plane of PHerc0343P, masking wrong-size chunks."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

BUCKET = "vesuvius-challenge-open-data"
LEVEL = "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/"


def read_plane(s3, z):
    """Return (height, width), uint8 pixels, a byte mask and incompatible keys."""
    with closing(s3.get_object(Bucket=BUCKET, Key=LEVEL + ".zarray")["Body"]) as body:
        meta = json.load(body)
    # The byte offsets below apply only to this raw, C-order uint8 layout.
    required = {
        "zarr_format": 2, "dtype": "|u1", "order": "C", "dimension_separator": "/",
        "compressor": None, "filters": None, "fill_value": 0,
    }
    if any(k not in meta or meta[k] != v for k, v in required.items()):
        raise ValueError("Unexpected array encoding, cannot use raw byte ranges")

    depth, height, width = meta["shape"]
    dz, dy, dx = meta["chunks"]
    if not 0 <= z < depth:
        raise ValueError(f"Choose a slice in 0..{depth - 1}")
    slab, offset = divmod(z, dz)
    prefix = f"{LEVEL}{slab}/"
    start = offset * dy * dx
    end = start + dy * dx - 1
    chunk_bytes = dz * dy * dx

    def read_tile(obj):
        key = obj["Key"]
        if obj["Size"] != chunk_bytes:
            return None
        # If a chunk was replaced since listing, fail instead of mixing versions.
        result = s3.get_object(
            Bucket=BUCKET, Key=key, IfMatch=obj["ETag"], Range=f"bytes={start}-{end}"
        )
        with closing(result["Body"]) as body:
            if result.get("ContentRange") != f"bytes {start}-{end}/{chunk_bytes}":
                raise ValueError(f"Unexpected byte range for {key}")
            tile = body.read()
            if len(tile) != dy * dx:
                raise ValueError(f"Short read for {key}")
            return tile

    # Unlisted chunks have the declared fill value. Only *present* chunks
    # with an incompatible size are unknown. Transport errors must propagate.
    pixels = bytearray(height * width)
    invalid = bytearray(height * width)
    skipped = []
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pages:
            tiles = []
            for obj in page.get("Contents", []):
                suffix = obj["Key"][len(prefix):]
                if not re.fullmatch(r"(0|[1-9][0-9]*)/(0|[1-9][0-9]*)", suffix):
                    continue
                row, col = map(int, suffix.split("/"))
                y, x = row * dy, col * dx
                if y < height and x < width:
                    tiles.append((y, x, obj))
            planes = pool.map(read_tile, (obj for _, _, obj in tiles))
            for (y, x, obj), plane in zip(tiles, planes):
                if plane is None:
                    skipped.append(obj["Key"])
                # Edge chunks are stored at full size. Clip both output axes.
                cols = min(dx, width - x)
                for i in range(min(dy, height - y)):
                    pos = (y + i) * width + x
                    if plane is None:
                        invalid[pos:pos + cols] = b"\x01" * cols
                    else:
                        pixels[pos:pos + cols] = plane[i * dx:i * dx + cols]
    return (height, width), pixels, invalid, skipped


def main():
    import botocore.session
    import matplotlib.pyplot as plt
    import numpy as np
    from botocore import UNSIGNED
    from botocore.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z", type=int, nargs="?", default=1800)
    args = parser.parse_args()
    session = botocore.session.get_session()
    config = Config(signature_version=UNSIGNED)
    client = session.create_client("s3", region_name="us-east-1", config=config)
    with closing(client) as s3:
        shape, pixels, invalid, skipped = read_plane(s3, args.z)

    data = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    mask = np.frombuffer(invalid, dtype=bool).reshape(shape)
    name = f"PHerc0343P-z{args.z}"
    np.savez_compressed(
        name + ".npz", data=data, invalid=mask, z=args.z,
        skipped_keys=np.asarray(skipped, dtype=str),
    )
    print(f"{name}: {len(skipped)} incompatible chunks, {mask.sum()} masked pixels")
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    cmap = plt.get_cmap("gray").with_extremes(bad="orange")
    ax.imshow(np.ma.array(data, mask=mask), cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    ax.set(title=f"PHerc0343P  |  z = {args.z}  |  orange = unknown", xlabel="x", ylabel="y")
    fig.savefig(name + ".png", dpi=150)


if __name__ == "__main__":
    main()
