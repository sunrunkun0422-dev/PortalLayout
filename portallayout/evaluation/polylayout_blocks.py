"""Memory-only fallback for the released PolyLayout (Apache-2.0) forward pass."""
from contextlib import ExitStack
from unittest.mock import patch


def _by_points(build, size):
    """Accumulate the additive normal equations over all sampled points, keeping V x V."""
    import torch

    def compute(layout, T, camera, p, F, Fi, mask, W, Wi):
        counts = []
        g, H = 0, 0
        for start in range(0, p.shape[-2], size):
            sl = slice(start, start + size)
            grad, hessian, valid = build(layout, T, camera, p[..., sl, :], F, Fi[..., sl, :],
                                         mask[..., sl] if mask is not None else None, W,
                                         Wi[..., sl, :] if Wi is not None else None)
            g = g + grad
            H = H + hessian
            counts.append(valid)
        return g, H, torch.cat(counts, -1)
    return compute


def blocked_forward(d, conf, model, inputs, seed):
    """Keep the original per-room sample_points call, optimizer and all observations."""
    from portallayout.evaluation.polylayout_floor import original
    assert len(inputs) == 1
    extract = model.extractor._forward

    def extract_small(data):
        images = data["image"]
        assert images.ndim == 5 and len(images) == 1
        result = {}
        for j in range(0, images.shape[1], 8):
            chunk = extract({"image": images[0,j:j+8]})
            for k, values in chunk.items():
                if k not in result:
                    result[k] = [v.new_empty((*images.shape[:2], *v.shape[1:])) for v in values]
                for dst, v in zip(result[k], values):
                    dst[0,j:j+8].copy_(v)
            del chunk
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(model.extractor, "_forward", extract_small))
        for opt in model.optimizer:
            stack.enter_context(patch.object(opt, "build_system_feat", _by_points(opt.build_system_feat, 8)))
        return original(d, conf, model, inputs, seed)
