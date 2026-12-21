"""Isolated inference-only memory fallback for PolyLayout edge normal equations.

Follows pixloc/pixlib/models/base_optimizer.py, PolyLayout e4220b7, Hanning
et al. (Apache-2.0). No changes to the upstream checkout, data or objective.
"""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import time

from portallayout.evaluation.benchmark_cases import PROJECT, case_key, check, read, save, sha, signature
from portallayout.evaluation.benchmark_runner import checkpoint, checked_result, contract

UPSTREAM = PROJECT.parent / "PolyLayout/pixloc/pixlib/models/base_optimizer.py"
GIB = 2 ** 30


def normal_equations(torch, jac, res, weights, stats, max_bytes=12 * GIB):
    """Keep all residuals. Reuse the outer product buffer when weighting it."""
    grad = torch.einsum('...ndi,...nd->...ni', jac, res)
    grad = (weights[..., None] * grad).sum(-2)

    def weighted_sum(block):
        matrix = torch.einsum('...ijk,...ijl->...ikl', block, jac)
        torch.mul(weights[..., None, None], matrix, out=matrix)
        return matrix.sum(-3)

    width = jac.shape[-1]
    row_bytes = jac.numel() * jac.element_size()  # one channel per residual
    stats["largest_bytes"] = max(stats["largest_bytes"], width * row_bytes)
    if width * row_bytes <= max_bytes:
        try:
            hessian = weighted_sum(jac)
            stats["inplace"] += 1
            return grad, hessian
        except torch.OutOfMemoryError:
            if not jac.is_cuda:
                raise
        torch.cuda.empty_cache()
    # If even one copy cannot fit, tile *parameter rows*, never views, samples
    # or rooms. Different block widths can affect floating-point reduction.
    step = max(1, min(GIB, max_bytes) // row_bytes)
    stats["tiled"] += 1
    return grad, torch.cat([weighted_sum(part) for part in jac.split(step, dim=-1)], dim=-2)


@contextmanager
def bounded_edges(torch, optimizer, threshold=GIB):
    original = optimizer.build_system
    stats = dict(inplace=0, tiled=0, largest_bytes=0)

    def build_system(self, J, res, weights):
        if (torch.is_inference_mode_enabled() and J.shape[-2] == 1 and
                J.dtype == weights.dtype and J.numel() * J.element_size() * J.shape[-1] > threshold):
            return normal_equations(torch, J, res, weights, stats)
        return original(self, J, res, weights)

    optimizer.build_system = build_system
    try:
        yield stats
    finally:
        optimizer.build_system = original


def verify_equations(torch, optimizer, device):
    """Match the original on manageable scalar edge systems before retrying."""
    generator = torch.Generator(device=device).manual_seed(74)
    stats = dict(inplace=0, tiled=0, largest_bytes=0)
    with torch.inference_mode():
        for width in (31, 40):
            def sample(*sizes):
                return torch.rand(*sizes, device=device, generator=generator)
            j, r, w = sample(8192, 1, width), sample(8192, 1), sample(8192)
            g, h = optimizer.build_system(None, j, r, w)
            g1, h1 = normal_equations(torch, j, r, w, stats)
            check(torch.equal(g, g1) and torch.equal(h, h1), "In-place edge calculation changed")
            g2, h2 = normal_equations(torch, j, r, w, stats, max_bytes=5 * 2**20)
            torch.testing.assert_close(g2, g)
            torch.testing.assert_close(h2, h)
    return stats


def eligible(path, case):
    error = path.with_suffix(".error.json")
    if path.exists() or not error.is_file():
        return False
    row = read(error)
    return (row["task"] == case_key(case) + "/joint" and "build_system_edge" in row["error"]
            and "base_optimizer.py" in row["error"] and "torch.OutOfMemoryError" in row["error"])


def evidence(error):
    return dict(origin_sha256=sha(error), adapter_sha256=sha(Path(__file__)),
                upstream_sha256=sha(UPSTREAM))


def recovery_signature(saved):
    return signature({key: saved[key] for key in ("case", "contract", "checksum", "recovery")})


def check_recovery(saved, path):
    record = saved["recovery"]
    check(saved["kind"] == "joint" and record["sources"] == evidence(path.with_suffix(".error.json"))
          and saved["recovery_sha256"] == recovery_signature(saved),
          "Invalid recovery record " + str(path))
    return record


def recover(root, cases):
    pending = [(c, checkpoint(root, c, "joint")) for c in cases]
    pending = [(c, p) for c, p in pending if eligible(p, c)]
    if not pending:
        return
    import torch
    from portallayout.evaluation import benchmark_poly as model
    conf = contract("poly", "cuda")
    check(read(root / "poly_contract.json") == conf, "Original inference contract changed")
    digest = signature(conf)
    from pixloc.pixlib.models.base_optimizer import BaseOptimizer
    tests = verify_equations(torch, BaseOptimizer, "cuda")
    print("CUDA edge verification", tests, flush=True)
    for case, path in pending:
        task = case_key(case) + "/joint"
        print("Recovering", task, flush=True)
        sources = evidence(path.with_suffix(".error.json"))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with bounded_edges(torch, BaseOptimizer) as stats:
            out = model.run(case, root, "cuda", stock=False)
        torch.cuda.synchronize()
        expected = {k for k, v in case["rooms"].items() if len(v) >= 2}
        check(set(out) == expected and expected, "Recovery room set changed")
        record = dict(sources=sources, strategy="weighted_edge_normal_equations",
                      verification=tests, statistics=stats, time=datetime.now().astimezone().isoformat())
        binding = dict(contract=digest, case=signature(case), checksum=signature(out), recovery=record)
        result = dict(**binding, kind="joint", predictions=out, recovery_sha256=recovery_signature(binding),
                      archived=False, seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated())
        check_recovery(result, path)
        check(not path.exists(), "Refusing to replace an existing prediction")
        save(path, result)
        checked_result(path, case, digest)
        print("Recovered", task, stats, result["seconds"], flush=True)
