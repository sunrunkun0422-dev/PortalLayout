from types import SimpleNamespace

import numpy as np
import pytest
import torch

from portallayout.continuation import wall_features as wall
from tools import prepare_wall_features as cache


def bearings(n, width=8):
    phi = torch.arange(width) * (2 * np.pi / width)
    return torch.stack((phi.cos(), phi.sin()), dim=-1).expand(n, width, 2).clone()


def test_project_same_point_in_two_unequal_height_views():
    rays = bearings(2)
    rays[1, :, 1].neg_()
    centers = torch.tensor([[0., 0., 1.], [0., 0., 2.]])
    point = torch.tensor([0., 1., 2.]).reshape(1, 1, 1, 1, 3)
    u, v = wall.project(point, centers, rays)
    torch.testing.assert_close(u.flatten(), torch.tensor([.3125, .8125]))
    torch.testing.assert_close(v.flatten(), torch.tensor([.25, .50]))


def test_full_stanford_rotation_and_mirrored_x():
    rotation = torch.tensor([[[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]])
    centers = torch.tensor([[3., 4., 5.]])
    points = torch.tensor([[2., 5., 5.], [3., 5., 6.]]).reshape(1, 1, 1, 2, 3)
    u, v = wall.project(points, centers, None, rotation)
    torch.testing.assert_close(u.flatten(), torch.tensor([.625, .5]))
    torch.testing.assert_close(v.flatten(), torch.tensor([.5, .25]))


def test_bilinear_wrap_and_vertical_border():
    x = torch.tensor([[1., 2., 3., 4.], [10., 20., 30., 40.]]).reshape(1, 1, 2, 4)
    padded = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
    u = torch.tensor([0., 1., .125, .25]).reshape(1, 1, 1, 1, 4)
    v = torch.tensor([0., 1., .5, .5]).reshape_as(u)
    torch.testing.assert_close(wall.sample_erp(padded, u, v).flatten(),
                               torch.tensor([2.5, 25., 5.5, 8.25]))


def test_four_view_cosines_are_ordered_by_neighbor_and_depth():
    base = torch.tensor([[1., 1.], [1., 0.], [-1., 0.], [0., 1.]])
    x = torch.zeros(4, 32, 2, 8)
    x[:, :2] = base[:, :, None, None]
    visual, corr = wall.correlate(x, torch.randn(4, 3), bearings(4))
    assert len(wall.GRID) == 80
    np.testing.assert_allclose(wall.GRID[[0, 9, 10, 69, 70, 79]], [.05, .95, 1, 15.75, 16, 20.5])
    assert visual.dtype == torch.float16 and visual.shape == (4, 8, 32)
    torch.testing.assert_close(visual[:, 0, :2].float(), base)
    assert corr.dtype == torch.int8 and corr.shape == (4, 8, 80, 3, 5)
    expected = torch.tensor([[90, -90, 90], [90, -127, 0], [-90, -127, 0], [90, 0, 0]],
                            dtype=torch.int8)
    torch.testing.assert_close(corr, expected[:, None, None, :, None].expand_as(corr))


def test_shift_applies_only_to_target():
    rays = bearings(2)
    x = torch.zeros(2, 32, 2, 8)
    x[:, :2] = rays.transpose(1, 2)[:, :, None]
    params = (x, torch.zeros(2, 3), rays)
    vis, wide = wall.correlate(*params, mode="wide", grid=[1.])
    shifted_vis, shifted = wall.correlate(*params, mode="shift", grid=[1.])
    assert (wide == 127).all() and (shifted == 0).all()
    torch.testing.assert_close(vis, shifted_vis)
    assert shifted.shape == (2, 8, 1, 1, 5)


def test_wide_and_narrow_compare_the_same_world_height_in_both_views():
    x = torch.zeros(2, 32, 2, 8)
    x[0, 0] = 1
    x[1, 0, 0] = 1
    x[1, 1, 1] = 1
    centers = torch.tensor([[0., 0., 1.], [0., 0., 2.]])
    _, wide = wall.correlate(x, centers, bearings(2), mode="wide", grid=[1.])
    _, narrow = wall.correlate(x, centers, bearings(2), mode="narrow", grid=[1.])
    # At anchor height, the target samples its bottom pixel centre. One metre
    # higher, the very same point lies on the target horizon, between both rows.
    assert (wide[0, ..., 2] == 0).all() and (wide[0, ..., 4] == 90).all()
    assert (narrow[0, ..., 2] == 0).all() and (narrow[0, ..., 4] < 10).all()


def test_frozen_projection_preserves_rng_and_visual_columns():
    x = torch.randn(2, 128, 4, 8)
    before = torch.random.get_rng_state()
    visual, reduced = wall.encode(x, 16, channels=64)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert reduced.shape == (2, 64, 4, 10)
    full, _ = wall.encode(x, 16, channels=0)
    torch.testing.assert_close(full, visual)


def test_resume_partial_cache_and_refuse_changed_channels(monkeypatch, tmp_path):
    uids = ["house/floor/a", "house/floor/b"]
    (tmp_path / "index").mkdir()
    (tmp_path / "index/observations.csv").write_text("test")
    (tmp_path / "manifest.json").write_text("test")
    monkeypatch.setattr(wall.inputs.old, "ROOT", tmp_path)
    monkeypatch.setattr(wall, "ZIND", tmp_path)
    monkeypatch.setattr(wall.inputs, "groups", lambda: {"train": uids})
    monkeypatch.setattr(wall.frontend, "_models", lambda _: [torch.nn.Identity()])
    monkeypatch.setattr(wall, "rooms", lambda split, wanted: ((uid, {}, [uid]) for uid in uids
                                                             if uid in wanted))
    monkeypatch.setattr(wall, "decode", lambda row: row)
    seen = []

    def fake_features(model, rgb, obs, records, mode, device, channels):
        seen.extend(rgb)
        return dict(view_ids=np.asarray(records))

    monkeypatch.setattr(wall, "features", fake_features)
    args = SimpleNamespace(out=tmp_path, mode="wide", workers=1, limit=1, channels=64, device="cpu")
    cache.prepare(args, "train")
    args.limit = None
    cache.prepare(args, "train")
    assert seen == uids
    (tmp_path / "wide" / (uids[0] + ".npz")).write_bytes(b"corrupt")
    cache.prepare(args, "train")
    assert seen == uids + uids[:1]
    args.channels = 0
    with pytest.raises(ValueError, match="Changed wall feature inputs"):
        cache.prepare(args, "train")
