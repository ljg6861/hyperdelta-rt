"""Custom high-performance Triton & Chunk-WY kernels for HyperDelta-RT."""

from src.kernels.triton_h_deltascan import (
    TRITON_AVAILABLE,
    ChunkwiseWYHDeltaScanRefFn,
    TritonHDeltaScanCoreFn,
    chunkwise_wy_h_deltascan_ref,
    exact_tril_inv_block_schur,
    is_triton_scan_enabled,
    triton_h_deltascan,
    triton_h_deltascan_from_chunks,
    triton_h_deltascan_step,
)

__all__ = [
    "TRITON_AVAILABLE",
    "ChunkwiseWYHDeltaScanRefFn",
    "TritonHDeltaScanCoreFn",
    "chunkwise_wy_h_deltascan_ref",
    "exact_tril_inv_block_schur",
    "is_triton_scan_enabled",
    "triton_h_deltascan",
    "triton_h_deltascan_from_chunks",
    "triton_h_deltascan_step",
]
