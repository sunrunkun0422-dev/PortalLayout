"""Deterministic horizontal bilinear interpolation for isolated layout training.

The original HorizonNet operation keeps height unchanged and interpolates
only width. A fixed linear matrix has the same align_corners=False rule and
avoids CUDA's nondeterministic bilinear backward kernel.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=32)
def _weights(input_width, output_width, dtype, device_string):
    if input_width < 1 or output_width < 1: raise ValueError("invalid interpolation width")
    calc_dtype = np.float64 if dtype == torch.float64 else np.float32
    positions = ((np.arange(output_width, dtype=calc_dtype) + calc_dtype(.5)) *
                 calc_dtype(input_width / output_width) - calc_dtype(.5))
    positions = np.maximum(positions, calc_dtype(0))
    left = np.minimum(np.floor(positions).astype(np.int64), input_width - 1)
    right = np.minimum(left + 1, input_width - 1)
    fraction = positions - left.astype(calc_dtype)
    fraction = np.clip(fraction, 0, 1)
    matrix = np.zeros((input_width, output_width), dtype=calc_dtype)
    columns = np.arange(output_width)
    np.add.at(matrix, (left, columns), 1 - fraction)
    np.add.at(matrix, (right, columns), fraction)
    return torch.as_tensor(matrix, dtype=dtype, device=torch.device(device_string))


def horizontal_bilinear(x, output_width):
    """Match bilinear interpolate with unchanged height and align_corners=False."""
    if x.ndim != 4 or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("deterministic interpolation requires FP32/FP64 BCHW input")
    if int(x.shape[-1]) == int(output_width):
        return x
    matrix = _weights(int(x.shape[-1]), int(output_width), x.dtype, str(x.device))
    return torch.matmul(x, matrix)


def deterministic_global_height_forward(module, x, out_w):
    """Runtime replacement for GlobalHeightConv.forward; same circular padding."""
    x = module.layer(x)
    factor = out_w // x.shape[3]
    if factor < 1: raise ValueError("unexpected feature-to-output width ratio")
    x = torch.cat([x[..., -1:], x, x[..., :1]], 3)
    return horizontal_bilinear(x, out_w + 2 * factor)[..., factor:-factor]
