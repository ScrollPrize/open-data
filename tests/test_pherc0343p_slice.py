"""Small in-memory S3 fixture for the PHerc0343P example. No AWS access."""

import io
import json
import unittest
from unittest.mock import Mock, patch

from examples.pherc0343p_slice import BUCKET, LEVEL, read_plane


class SliceTest(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "zarr_format": 2, "dtype": "|u1", "order": "C", "dimension_separator": "/",
            "compressor": None, "filters": None, "fill_value": 0,
            "shape": [3, 3, 5], "chunks": [2, 2, 3],
        }
        self.s3 = Mock()
        self.s3.get_object.side_effect = self.get
        self.pages = self.s3.get_paginator.return_value.paginate
        self.pages.return_value = [{"Contents": [self.obj("0/0/0")]}]
        self.tile = bytes(range(1, 7))
        self.content_range = "bytes 6-11/12"

    @staticmethod
    def obj(key, size=12):
        return {"Key": LEVEL + key, "Size": size, "ETag": '"version"'}

    def get(self, *, Bucket, Key, **args):
        self.assertEqual(Bucket, BUCKET)
        if Key == LEVEL + ".zarray":
            return {"Body": io.BytesIO(json.dumps(self.meta).encode())}
        return {"ContentRange": self.content_range, "Body": io.BytesIO(self.tile)}

    def test_slice_across_pages_with_clipped_edges_and_sparse_fill(self):
        self.pages.return_value = [
            {"Contents": [self.obj("0/0/1"), self.obj("0/1/0", 96)]},
            {"Contents": [self.obj("0/1/1"), self.obj("0/9/9"), self.obj("0/note")]},
        ]
        shape, data, mask, skipped = read_plane(self.s3, 1)
        self.assertEqual(shape, (3, 5))
        self.assertEqual(data, bytes([0, 0, 0, 1, 2, 0, 0, 0, 4, 5, 0, 0, 0, 1, 2]))
        self.assertEqual(mask, bytes(10) + b"\x01" * 3 + bytes(2))
        self.assertEqual(skipped, [LEVEL + "0/1/0"])
        self.pages.assert_called_once_with(Bucket=BUCKET, Prefix=LEVEL + "0/")
        self.assertEqual(self.s3.get_object.call_count, 3)
        for key in ("0/0/1", "0/1/1"):
            self.s3.get_object.assert_any_call(
                Bucket=BUCKET, Key=LEVEL + key, Range="bytes=6-11", IfMatch='"version"'
            )

    def test_final_slab_and_small_incompatible_edge(self):
        self.pages.return_value = [{"Contents": [self.obj("1/1/1", 2), self.obj("1/0/0")]}]
        self.content_range = "bytes 0-5/12"
        _, data, mask, skipped = read_plane(self.s3, 2)
        self.pages.assert_called_once_with(Bucket=BUCKET, Prefix=LEVEL + "1/")
        self.assertEqual(data[:3], b"\x01\x02\x03")
        self.assertEqual(mask, bytes(13) + b"\x01\x01")
        self.assertEqual(skipped, [LEVEL + "1/1/1"])
        self.s3.get_object.assert_called_with(
            Bucket=BUCKET, Key=LEVEL + "1/0/0", Range="bytes=0-5", IfMatch='"version"'
        )

    def test_unlisted_slab_is_fill(self):
        self.pages.return_value = [{}]
        self.assertEqual(read_plane(self.s3, 0), ((3, 5), bytes(15), bytes(15), []))

    def test_incompatible_layout_fails_before_listing(self):
        for field, value in [("order", "F"), ("compressor", {}), ("filters", [{}]),
                             ("dtype", "<u2"), ("fill_value", 17), ("dimension_separator", ".")]:
            with self.subTest(field=field), patch.dict(self.meta, {field: value}):
                with self.assertRaises(ValueError):
                    read_plane(self.s3, 0)
        self.pages.assert_not_called()

    def test_out_of_bounds(self):
        for z in (-1, 3):
            with self.assertRaises(ValueError):
                read_plane(self.s3, z)
        self.pages.assert_not_called()

    def test_ignored_range_and_truncated_body_are_errors(self):
        self.content_range = None
        with self.assertRaisesRegex(ValueError, "range"):
            read_plane(self.s3, 1)
        self.content_range = "bytes 6-11/12"
        self.tile = b"\x01"
        with self.assertRaisesRegex(ValueError, "Short read"):
            read_plane(self.s3, 1)

    def test_transport_failure_does_not_produce_fill(self):
        self.s3.get_object.side_effect = [
            self.get(Bucket=BUCKET, Key=LEVEL + ".zarray"), TimeoutError()
        ]
        with self.assertRaises(TimeoutError):
            read_plane(self.s3, 1)
