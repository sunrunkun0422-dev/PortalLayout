#!/usr/bin/env python3
"""House-isolated Bi-Layout training with true epoch-boundary resume.

Uses the existing Bi-Layout model, losses, augmentations, train/validation
functions and selection metric. It does not consume opening-state reviews.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portallayout.opening_benchmark.layout_setup import IMAGENET_RESNET50_SHA256
from portallayout.opening_benchmark.deterministic_interpolation import deterministic_global_height_forward
from portallayout.opening_benchmark.resume import random_state, restore_random_state, save_atomic
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic


def source_fingerprint():
    paths = [ROOT / "main.py", Path(__file__).resolve(), ROOT / "portallayout/opening_benchmark/resume.py",
             ROOT / "portallayout/opening_benchmark/deterministic_interpolation.py"]
    for name in ("config", "datasets", "models", "utils", "preprocessing", "geometry", "evaluation", "postprocessing"):
        paths.extend((ROOT / "portallayout" / name).rglob("*.py"))
    return fingerprint({str(p.relative_to(ROOT)): content_hash(p) for p in sorted(set(paths))})


def dataset_inventory(loader, allowed_houses):
    """Fingerprint identities and file metadata; no ground-truth test houses."""
    rows, counts = [], {}
    for item in loader.dataset.data:
        path = Path(item["img_path"]).resolve()
        house = str(item["id"]).split("_", 1)[0]
        if house not in allowed_houses or house not in path.parts:
            raise ValueError("dataset contains an image outside its assigned houses")
        stat = path.stat()
        rows.append([str(item["id"]), str(path), stat.st_size, stat.st_mtime_ns])
        counts[house] = counts.get(house, 0) + 1
    if not rows: raise ValueError("isolated dataset has no eligible samples")
    return {"images": len(rows), "houses": len(counts), "identity_metadata_fingerprint": fingerprint(rows),
            "note": "image size/mtime fingerprint, not a full image-content hash"}


def run(args):
    import fcntl
    import main as legacy
    from portallayout.config.defaults import get_config, get_rank_config
    from portallayout.models.modules.horizon_net_feature_extractor import GlobalHeightConv

    setup_path, cfg_path = Path(args.setup_report).resolve(), Path(args.config).resolve()
    setup = json.loads(setup_path.read_text())
    if setup.get("schema_version") != "opening-benchmark.layout-setup.v1": raise ValueError("invalid setup report")
    if content_hash(cfg_path) != setup["generated_config_sha256"]: raise ValueError("layout setup config changed")
    data_root = cfg_path.parent / "dataset"
    partition_path = data_root / "zind_partition.json"
    if content_hash(partition_path) != setup["partition_sha256"]: raise ValueError("house partition changed")
    partition = json.loads(partition_path.read_text())
    fit, selection = set(setup["fit_houses"]), set(setup["selection_houses"])
    if set(partition["train"]) != fit or set(partition["val"]) != selection or partition["test"] or fit & selection:
        raise ValueError("layout training partition is not isolated")
    if setup.get("calibration_or_test_symlinked") is not False or setup.get("test_partition_empty") is not True:
        raise ValueError("held-out isolation not verified")
    data_house_dirs = {x.name for x in data_root.iterdir() if x.is_dir() and x.name.isdigit()}
    if data_house_dirs != fit | selection: raise ValueError("dataset root contains missing or extra houses")
    initial_weights = ROOT / "checkpoints/resnet50-0676ba61.pth"
    if content_hash(initial_weights) != IMAGENET_RESNET50_SHA256: raise ValueError("ImageNet initialization changed")
    args_cfg = argparse.Namespace(cfg=str(cfg_path), mode="train", device=args.device, no_ckpt=True, hidden_bar=True)
    config = get_rank_config(get_config(args_cfg), 0, 1)
    output = Path(args.output).resolve()
    allowed_root = Path(setup["output_checkpoint_root"]).resolve()
    if not args.smoke:
        output.relative_to(allowed_root)
        if output != Path(config.CKPT.DIR).resolve(): raise ValueError("formal output differs from frozen config")
    elif output == allowed_root or allowed_root in output.parents or data_root in output.parents:
        raise ValueError("smoke output must be separate from training and dataset roots")
    config.defrost()
    config.CKPT.DIR = str(output)
    config.LOGGER.DIR = str(output / "logs")
    config.CKPT.RESULT_DIR = str(output / "results")
    if args.smoke:
        config.DATA.FOR_TEST_INDEX = args.smoke_limit
        config.TRAIN.EPOCHS = args.smoke_epochs
    config.freeze()
    if config.TRAIN.SCRATCH or config.TRAIN.LOAD_CKPT or config.AMP_OPT_LEVEL != "O0":
        raise ValueError("requires non-destructive fresh initialization and FP32")
    if config.TRAIN.DETERMINISTIC and os.environ.get("PYTHONHASHSEED") != str(config.SEED):
        raise ValueError("set PYTHONHASHSEED to the frozen training seed before starting Python")
    if config.TRAIN.DETERMINISTIC and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("deterministic CUDA requires a supported CUBLAS_WORKSPACE_CONFIG")
    if args.device.startswith("cuda") and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    if args.resume and not (output / "last.pt").is_file(): raise ValueError("resume requires last.pt")
    if not args.resume and output.exists() and any(output.iterdir()): raise ValueError("output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+") as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError("another process already owns this training run")
        status_path = output / "status.json"
        started = time.time()
        try:
            os.makedirs(config.LOGGER.DIR, exist_ok=True)
            logger = legacy.build_logger(config)
            writer = legacy.SummaryWriter(str(output / "tensorboard"))
            torch.hub._hub_dir = config.CKPT.PYTORCH
            legacy.init_env(config.SEED, config.TRAIN.DETERMINISTIC, config.DATA.NUM_WORKERS)
            torch.use_deterministic_algorithms(bool(config.TRAIN.DETERMINISTIC))
            if args.device.startswith("cuda"): torch.cuda.set_device(args.device)
            with patch("torch.hub.download_url_to_file", side_effect=RuntimeError("network weight download prohibited")):
                model, optimizer, criterion, scheduler = legacy.build_model(config, logger)
            train_loader, val_loader = legacy.build_loader(config, logger)
            train_inventory, selection_inventory = dataset_inventory(train_loader, fit), dataset_inventory(val_loader, selection)
            annotations = {h: content_hash(data_root / h / "zind_data.json") for h in sorted(fit | selection)}
            contract = {"schema_version": "opening-benchmark.isolated-layout-training.v1",
                "setup_report_sha256": content_hash(setup_path), "config_sha256": content_hash(cfg_path),
                "partition_sha256": content_hash(partition_path), "initialization_sha256": content_hash(initial_weights),
                "annotation_fingerprint": fingerprint(annotations), "code_fingerprint": source_fingerprint(),
                "training": train_inventory, "selection": selection_inventory,
                "device": args.device, "seed": config.SEED, "epochs": config.TRAIN.EPOCHS,
                "batch_size": config.DATA.BATCH_SIZE, "num_workers": config.DATA.NUM_WORKERS,
                "smoke": args.smoke, "smoke_limit": args.smoke_limit if args.smoke else None,
                "model_selection": "original_validation_full_3d", "torch_version": torch.__version__,
                "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
                "deterministic_algorithms": bool(config.TRAIN.DETERMINISTIC),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "interpolation": "mathematically_equivalent_horizontal_bilinear_matrix_for_deterministic_cuda_backward",
                "optimizer_resume": "exact_state_epoch_boundary", "heldout_images_read": False}
            contract_path = output / "contract.json"
            if args.resume:
                if not contract_path.exists() or json.loads(contract_path.read_text()) != contract:
                    raise ValueError("resume contract changed")
            else:
                write_json_atomic(contract_path, contract)
            start_epoch, history, best = 0, [], -float("inf")
            generator = torch.Generator().manual_seed(config.SEED)
            if args.resume:
                saved = torch.load(str(output / "last.pt"), map_location="cpu")
                if saved.get("contract") != contract or len(saved.get("history", [])) != saved.get("epoch_completed"):
                    raise ValueError("invalid or mismatched layout checkpoint")
                model.load_state_dict(saved["net"], strict=True)
                optimizer.load_state_dict(saved["optimizer"])
                if (scheduler is None) != (saved.get("scheduler") is None): raise ValueError("scheduler contract mismatch")
                if scheduler is not None: scheduler.load_state_dict(saved["scheduler"])
                restore_random_state(saved["random_state"], generator, args.device)
                start_epoch, history, best = saved["epoch_completed"], saved["history"], saved["best_selection_full_3d"]
            original_criterion = legacy.calc_criterion
            def finite_criterion(*a, **k):
                value = original_criterion(*a, **k)
                if not torch.isfinite(value[0]).all(): raise ValueError("nonfinite layout loss")
                return value
            legacy.calc_criterion = finite_criterion
            for epoch in range(start_epoch, config.TRAIN.EPOCHS):
                epoch_start = time.time()
                progress = {"status":"running", "pid":os.getpid(), "epoch":epoch+1,
                    "completed_epochs":epoch, "total_epochs":config.TRAIN.EPOCHS, "contract_sha256":content_hash(contract_path),
                    "batch":0, "batches_in_epoch":len(train_loader), "phase":"training",
                    "smoke":args.smoke, "heldout_images_read":False}
                write_json_atomic(status_path, progress)
                original_step = optimizer.step
                def monitored_step(*step_args, **step_kwargs):
                    value = original_step(*step_args, **step_kwargs)
                    progress["batch"] += 1
                    if progress["batch"] % 100 == 0:
                        progress["epoch_elapsed_seconds"] = round(time.time() - epoch_start, 2)
                        write_json_atomic(status_path, progress)
                    return value
                with patch.object(GlobalHeightConv, "forward", deterministic_global_height_forward), patch.object(optimizer, "step", monitored_step):
                    legacy.train_an_epoch(model, train_loader, optimizer, criterion, config, logger, writer, epoch)
                    progress["phase"] = "selection_validation"
                    progress["epoch_elapsed_seconds"] = round(time.time() - epoch_start, 2)
                    write_json_atomic(status_path, progress)
                    metrics, new_metrics, oracle_metrics = legacy.val_an_epoch(model, val_loader, criterion, config, logger, writer, epoch)
                score = float(metrics["full_3d"])
                if not math.isfinite(score): raise ValueError("nonfinite selection metric")
                if scheduler is not None and (getattr(scheduler, "min_lr", None) is None or optimizer.param_groups[0]["lr"] > scheduler.min_lr):
                    scheduler.step()
                history.append({"epoch":epoch+1,"selection_full_3d":score,"learning_rate":optimizer.param_groups[0]["lr"]})
                is_best = score > best
                best = max(best, score)
                payload = {"schema_version":"opening-benchmark.isolated-layout-checkpoint.v1", "net":model.state_dict(),
                    "optimizer":optimizer.state_dict(), "scheduler":None if scheduler is None else scheduler.state_dict(),
                    "epoch":epoch, "epoch_completed":epoch+1, "accuracy":score, "best_selection_full_3d":best,
                    "history":history, "contract":contract, "random_state":random_state(generator,args.device)}
                if is_best: save_atomic(output / "best.pt", payload)
                save_atomic(output / "last.pt", payload)
                if args.smoke and args.smoke_capture_first and epoch == 0:
                    os.link(str(output / "last.pt"), str(output / "epoch1_test_snapshot.pt"))
                write_json_atomic(output / "training_report.json", {"status":"running" if epoch+1<config.TRAIN.EPOCHS else "complete",
                    "contract":contract, "history":history, "best_selection_full_3d":best})
                if args.smoke_stop_after and epoch+1 == args.smoke_stop_after and epoch+1 < config.TRAIN.EPOCHS:
                    writer.close()
                    result = {"status":"interrupted_for_resume_test", "completed_epochs":epoch+1,
                              "total_epochs":config.TRAIN.EPOCHS, "smoke":True, "heldout_images_read":False}
                    write_json_atomic(status_path, result)
                    return result
            writer.close()
            result = {"status":"complete", "completed_epochs":len(history), "total_epochs":config.TRAIN.EPOCHS,
                      "best_selection_full_3d":best, "smoke":args.smoke, "heldout_images_read":False,
                      "last_checkpoint_sha256":content_hash(output / "last.pt")}
            write_json_atomic(status_path, result)
            return result
        except BaseException as exc:
            write_json_atomic(status_path, {"status":"failed", "error_type":type(exc).__name__, "error":str(exc),
                "elapsed_seconds":round(time.time()-started,2), "resume_checkpoint_exists":(output / "last.pt").exists(),
                "smoke":args.smoke, "heldout_images_read":False})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("setup-report", "config", "output"): parser.add_argument("--"+name, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-limit", type=int, default=2)
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-stop-after", type=int)
    parser.add_argument("--smoke-capture-first", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke_limit < 1 or args.smoke_epochs < 1: raise ValueError("smoke limits must be positive")
    if args.smoke_stop_after is not None and (not args.smoke or not 0 < args.smoke_stop_after < args.smoke_epochs):
        raise ValueError("intentional interruption is available only for an unfinished smoke run")
    if args.smoke_capture_first and not args.smoke: raise ValueError("test snapshot is available only for smoke runs")
    print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
