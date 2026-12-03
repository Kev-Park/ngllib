"""PyChunkedGraph node ids: the layer and chunk a node lives in.

An id packs, from the top bit down: the layer (8 bits), then the chunk's x, y
and z (`spatial_bits[layer]` bits each), then a segment counter. Chunk (0,0,0)
starts at the volume's voxel offset, in base-resolution voxels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

LAYER_BITS = 8


@dataclass(frozen=True)
class ChunkGeometry:
    chunk_size: tuple[int, int, int]
    voxel_offset: tuple[int, int, int]
    spatial_bits: Mapping[int, int]
    resolution_nm: tuple[float, float, float] = (16.0, 16.0, 40.0)   # one base voxel

    @classmethod
    def from_cloudvolume(cls, cv: Any) -> "ChunkGeometry":
        """From a graphene CloudVolume's metadata."""
        meta = cv.meta
        bits = {int(k): int(v) for k, v in meta.info["graph"]["spatial_bit_masks"].items()}
        offset = (tuple(int(v) for v in meta.voxel_offset(0))
                  if meta.chunks_start_at_voxel_offset else (0, 0, 0))
        return cls(tuple(int(v) for v in meta.graph_chunk_size), offset, bits,
                   tuple(float(v) for v in meta.resolution(0)))

    def chunk_center_nm(self, ids) -> np.ndarray:
        """(n, 3) centre of each level-2 node's chunk, in nm (a rough position:
        the graph stores no coordinates)."""
        size = np.asarray(self.chunk_size, dtype=np.float64)
        vox = np.asarray(self.voxel_offset) + (self.chunk(ids) + 0.5) * size
        return vox * np.asarray(self.resolution_nm)

    def layer(self, ids) -> np.ndarray:
        return (np.asarray(ids, dtype=np.uint64) >> np.uint64(64 - LAYER_BITS)).astype(np.int64)

    def chunk(self, ids) -> np.ndarray:
        """(n, 3) chunk coordinates of each id, at its own layer."""
        ids = np.atleast_1d(np.asarray(ids, dtype=np.uint64))
        out = np.zeros((ids.size, 3), dtype=np.int64)
        layers = self.layer(ids)
        for layer in np.unique(layers):
            sel = layers == layer
            b = self.spatial_bits[int(layer)]
            mask = np.uint64((1 << b) - 1)
            top = 64 - LAYER_BITS
            for axis in range(3):
                shift = np.uint64(top - (axis + 1) * b)
                out[sel, axis] = ((ids[sel] >> shift) & mask).astype(np.int64)
        return out

    def node_id(self, layer: int, chunk, segment: int) -> int:
        """The id of `segment` in `chunk` at `layer` (inverse of layer/chunk)."""
        b = self.spatial_bits[layer]
        top = 64 - LAYER_BITS
        v = layer << top
        for axis in range(3):
            v |= int(chunk[axis]) << (top - (axis + 1) * b)
        return v | int(segment)

    def bounds(self, lo, hi) -> np.ndarray:
        """(3, 2) base-voxel box covering layer-2 chunks lo..hi inclusive."""
        size = np.asarray(self.chunk_size, dtype=np.int64)
        off = np.asarray(self.voxel_offset, dtype=np.int64)
        start = off + np.asarray(lo, dtype=np.int64) * size
        stop = off + (np.asarray(hi, dtype=np.int64) + 1) * size
        return np.stack([start, stop], axis=1)
