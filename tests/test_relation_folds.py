"""Out-of-fold isolation, model provenance and exact optimizer recovery on CPU."""

import pytest
import torch

from portallayout.engine import relation_folds as folds


def _split():
    mapping = {f"{i:04}": i % 5 for i in range(10)}
    rooms = [f"{h}/floor_{f}/room" for h in mapping for f in (1, 2)]
    return dict(train=rooms, selection=["0100/floor_1/room"]), mapping


def test_household_exclusion_and_order():
    groups, mapping = _split()
    held = []
    for f in range(5):
        ids, excluded = folds.split_ids(groups["train"], groups["selection"], mapping, f)
        assert len(ids) == 16 and ids == sorted(ids)
        assert not (set(excluded) & {groups["train"][i][:4] for i in ids})
        held.extend(excluded)
    assert sorted(held) == sorted(mapping)
    with pytest.raises(ValueError, match="household"):
        folds.split_ids(groups["train"], groups["train"][:1], mapping, 1)


def test_restart_after_optimization_and_hash_binding(tmp_path, monkeypatch):
    groups, mapping = _split()
    ids, base = folds.fold_contract(groups, mapping, dict(arm="Z3"), 2, None)
    # Shorten the synthetic run without permitting reduced real training.
    monkeypatch.setattr(folds, "EPOCHS", 3)
    monkeypatch.setattr(folds, "source", lambda: (groups, mapping, dict(arm="Z3")))
    monkeypatch.setattr(folds.runner, "network", lambda arm: torch.nn.Linear(1, 1))
    calls = []

    def train(model, opt, scaler, batch, arm, seed, epoch, micro, device):
        assert batch == ids and arm == "Z3" and seed == 123 and micro == 2
        calls.append(epoch)
        opt.zero_grad()
        loss = model(torch.randn(3, 1)).square().mean()
        loss.backward()
        opt.step()
        return {"total": float(loss)}

    def validation(model, rooms, val, pool, micro):
        assert rooms == groups["selection"]
        # Only complete validation coverage may improve the incumbent.
        if calls == [1, 2]:
            raise RuntimeError("test interruption")
        return {"eligible": True, "score": float(calls[-1])}

    monkeypatch.setattr(folds.runner, "train_epoch", train)
    monkeypatch.setattr(folds.runner, "validation", validation)
    spec = dict(base, seed=123, device="cpu", epochs=3)
    run = tmp_path / "restart"
    args = (ids, groups["selection"], {}, None)
    with pytest.raises(RuntimeError, match="interruption"):
        folds.fit(run, spec, *args)
    result = folds.fit(run, spec, *args)
    assert calls == [1, 2, 2, 3] and result["best_epoch"] == 3
    assert folds.fit(run, spec, *args) == result and len(calls) == 4
    reference = tmp_path / "independent"
    folds.fit(reference, spec, *args)
    one, two = [folds.load_fold(p, 2, [123], "cpu")["Z3_123"] for p in (run, reference)]
    assert not one.training
    for a, b in zip(one.parameters(), two.parameters()):
        assert torch.equal(a, b)
    folder = run / "f2_Z3_123"
    with pytest.raises(ValueError, match="contract"):
        folds.fit(run, dict(spec, epochs=2), *args)
    with pytest.raises(ValueError, match="another training contract"):
        folds._restore(folder / "last.pt", "other")
    with (folder / "best.pt").open("ab") as stream:
        stream.write(b"invalid")
    with pytest.raises(ValueError, match="mismatch"):
        folds.load_fold(run, 2, [123], "cpu")


def test_preview_is_never_used_for_floor_training(tmp_path, monkeypatch):
    groups, mapping = _split()
    monkeypatch.setattr(folds, "source", lambda: (groups, mapping, dict(arm="Z3")))
    _, short = folds.fold_contract(groups, mapping, dict(arm="Z3"), 3, 1)
    folds.data.frozen(tmp_path / "f3_Z3_123" / "contract.json", dict(short, epochs=60, seed=123))
    with pytest.raises(ValueError, match="preview"):
        folds.load_fold(tmp_path, 3, [123], "cpu")
