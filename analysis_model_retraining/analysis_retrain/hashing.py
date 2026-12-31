"""Exact and orientation-aware near-duplicate fingerprints."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .io_utils import sha256_file


def file_sha256(path):
    return sha256_file(path)


def dhash_bits(rgb, hash_size=8):
    """Difference hash. Returns 64 bits in row-major order."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("dhash expects an RGB image")
    gray = rgb.mean(axis=2).astype(np.uint8)
    image = Image.fromarray(gray, mode="L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.BILINEAR,
    )
    values = np.asarray(image, dtype=np.int16)
    bits = values[:, 1:] > values[:, :-1]
    return bits.reshape(-1)


def pack_bits(bits):
    bits = np.asarray(bits, dtype=np.uint64).reshape(-1)
    if bits.size != 64:
        raise ValueError("expected 64 hash bits")
    powers = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))
    return np.bitwise_or.reduce(bits * powers)


def dihedral_hashes(rgb):
    """Eight hashes: four rotations, each with and without a horizontal flip."""
    packed = []
    for turns in range(4):
        rotated = np.rot90(rgb, turns, axes=(0, 1))
        packed.append(pack_bits(dhash_bits(rotated)))
        flipped = np.flip(rotated, axis=1)
        packed.append(pack_bits(dhash_bits(flipped)))
    return np.asarray(packed, dtype=np.uint64)


def min_dihedral_distance(query_hashes, reference_hashes):
    """Minimum Hamming distance between two sets of eight packed hashes.

    query_hashes: shape (8,)
    reference_hashes: shape (N, 8)
    returns: shape (N,)
    """
    query = np.asarray(query_hashes, dtype=np.uint64).reshape(1, 1, 8)
    reference = np.asarray(reference_hashes, dtype=np.uint64)
    if reference.size == 0:
        return np.zeros((0,), dtype=np.int16)
    compared = np.bitwise_xor(reference[:, :, None], query)
    distances = np.bitwise_count(compared)
    return distances.min(axis=(1, 2)).astype(np.int16)


def min_distance_block(left_hashes, right_hashes, block_size=128):
    """Pairwise minimum dihedral distance. Returns shape (left, right)."""
    left = np.asarray(left_hashes, dtype=np.uint64)
    right = np.asarray(right_hashes, dtype=np.uint64)
    output = np.empty((left.shape[0], right.shape[0]), dtype=np.int16)
    for start in range(0, left.shape[0], block_size):
        stop = min(start + block_size, left.shape[0])
        block = left[start:stop]
        compared = np.bitwise_xor(block[:, None, :, None], right[None, :, None, :])
        output[start:stop] = np.bitwise_count(compared).min(axis=(2, 3))
    return output
