"""End-to-end safeguards without starting services or reading the benchmark."""

from types import SimpleNamespace

import pytest

from portallayout.continuation import relation_inputs as data
from portallayout.engine import relation_inference as inference
from portallayout.models.floor_relations import FloorRelations
from tools import run_floor_relations as pipeline


def tiny():
    case = dict(dataset="zind", group="a/f", draw=0, rooms={"0": [{}, {}], "1": [{}, {}]})
    rooms = {
        str(k): dict(status="ok", single=False, xy=[[x, 0], [x + 2, 0], [x + 2, 2], [x, 2]])
        for k, x in enumerate((0.0, 2.25))
    }
    predictions = {"Z3_123/" + k: rooms for k in ("hard", "A4", "A7")}
    return dict(case=case, predictions=predictions, views={"0": [], "1": []}, entropy={})


def test_zero_intervention_and_retrained_controls():
    packet = tiny()
    model = FloorRelations().eval()
    nets = {
        v: (model, {"eligible": True}) for v in ("full", "none", "wo", "mlp", "detached", "entropy")
    }
    run = inference.run_case(
        packet,
        None,
        "selection",
        123,
        nets,
        "cpu",
        ["portal"],
        dict(thickness=0.12, feasible=False),
        controls_only=True,
    )
    assert set(run["arms"]) == {
        "M2",
        "C0",
        "C5",
        "C7",
        "Retrain0",
        "RetrainWO",
        "MLP",
        "Detached",
        "Entropy",
    }
    for name in ("C0", "Retrain0"):
        assert run["arms"][name]["predictions"] == run["arms"]["M2"]["predictions"]
    assert run["review"] == []


def test_predict_replay_skips_existing_and_never_reads_labels(tmp_path, monkeypatch):
    packet = tiny()
    monkeypatch.setattr(
        inference, "load_models", lambda *a: {123: {"full": (None, {"eligible": False})}}
    )
    monkeypatch.setattr(inference.io, "observations", lambda *a: [packet])

    def forbidden(*args):
        raise AssertionError("No target access or repeated inference")

    monkeypatch.setattr(inference.io, "targets", forbidden)
    data.frozen(tmp_path / "observations/selection/contract.json", {"role": "selection"})

    def fake_run(packet, root, role, seed, models, device, backends, fixed, singles, controls_only):
        assert fixed["thickness"] == 0.12 and not fixed["feasible"]
        return {"review": []}

    monkeypatch.setattr(inference, "run_case", fake_run)
    args = (tmp_path, "smoke", "demo", "selection", "cpu", (123,), ("full",), ("portal",))
    inference.infer(*args)
    monkeypatch.setattr(inference, "run_case", forbidden)
    inference.infer(*args)
    with pytest.raises(ValueError, match="Changed contract"):
        inference.infer(*args, singles=True)


def test_order_and_resume_contract(tmp_path, monkeypatch):
    jobs = dict(pipeline.stages(tmp_path))
    order = list(jobs)
    assert order.index("folds") < order.index("train") < order.index("fit")
    assert order.index("fixed") < order.index("test") < order.index("baselines")
    assert order.index("predict") < order.index("report") < order.index("controls")
    assert "--folds" in jobs["train"]
    assert set(pipeline.BENCHMARK) <= set(jobs["report"])
    assert "calibration" not in jobs["report"]
    monkeypatch.setattr(pipeline, "stages", lambda root: [("fit", ("train_floor_relations",))])
    monkeypatch.setattr(pipeline, "sources", lambda: {"file": "v1"})
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda path: SimpleNamespace(free=2**30))
    calls = []

    class Fake:
        pid = 42

        def __init__(self, command, **kw):
            calls.append(command)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def wait(self):
            self.returncode = int(len(calls) == 1)
            return self.returncode

    monkeypatch.setattr(pipeline.subprocess, "Popen", Fake)
    with pytest.raises(RuntimeError):
        pipeline.run(tmp_path)
    assert pipeline.read(tmp_path / "pipeline.json")["state"] == "failed"
    pipeline.run(tmp_path)
    pipeline.run(tmp_path)
    assert len(calls) == 2 and calls[0] == calls[1]
    monkeypatch.setattr(pipeline, "sources", lambda: {"file": "v2"})
    with pytest.raises(ValueError, match="Changed pipeline"):
        pipeline.run(tmp_path)


def test_shortened_job_cannot_satisfy_full_run(tmp_path):
    path = tmp_path / "status_fresh.json"
    pipeline.save(path, dict(complete=True, count=16))
    assert not pipeline.complete(tmp_path, "fresh")
    pipeline.save(path, dict(complete=True, count=291))
    assert not pipeline.complete(tmp_path, "fresh")
    case = tmp_path / "observations/fresh/zind/h/floor"
    case.mkdir(parents=True)
    for i in range(291):
        (case / f"{i}.pkl.gz").touch()
    assert pipeline.complete(tmp_path, "fresh")
    (tmp_path / "folds").mkdir()
    pipeline.save(tmp_path / "folds/status.json", dict(stage="finished", count=15, epochs=60, limit=10))
    assert not pipeline.complete(tmp_path, "folds")


def test_external_jobs_must_finish_before_first_child(tmp_path, monkeypatch):
    waiting = []
    monkeypatch.setattr(pipeline, "wait", lambda root, name, update: waiting.append(name))
    monkeypatch.setattr(pipeline, "complete", lambda root, name: name != "folds")
    with pytest.raises(RuntimeError, match="Incomplete external"):
        pipeline.run(tmp_path, after_existing=True)
    assert waiting == ["selection", "fresh", "poly-selection", "folds"]
    assert pipeline.read(tmp_path / "pipeline.json")["done"] == []


def test_scratch_is_private_and_space_is_reserved(tmp_path, monkeypatch):
    cache = tmp_path / "temporary"
    pipeline.bind_training_cache(tmp_path, cache)
    pipeline.bind_training_cache(tmp_path, cache)
    assert (tmp_path / "observations/train/zind").resolve() == cache
    with pytest.raises(ValueError):
        pipeline.bind_training_cache(tmp_path, tmp_path / "other")
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: SimpleNamespace(free=900 * 2**20))
    with pytest.raises(RuntimeError, match="Temporary"):
        pipeline.check_space(tmp_path, "train", cache)
    with pytest.raises(RuntimeError, match="Insufficient"):
        pipeline.check_space(tmp_path, "train", None)
