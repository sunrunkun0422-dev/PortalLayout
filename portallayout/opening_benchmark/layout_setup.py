"""Prepare an isolated, non-destructive Bi-Layout training root."""
from __future__ import annotations

from pathlib import Path

import yaml

from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


IMAGENET_RESNET50_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"


def prepare_layout_training(protocol, raw_root, simplicity_file, base_config, resnet_weights, output,
                            seed=123, batch_size=1, num_workers=2):
    """Create only train/selection symlinks, configuration and provenance.

    This does not start training. The legacy trainer's destructive scratch
    option and checkpoint warm start are both explicitly disabled.
    """
    raw_root, output = Path(raw_root).resolve(), Path(output).resolve()
    if output == raw_root or raw_root in output.parents or output in raw_root.parents:
        raise ValueError("layout setup must be outside the raw dataset")
    if output.exists() and any(output.iterdir()):
        raise ValueError("layout setup output must be new or empty")
    if batch_size < 1 or num_workers < 0: raise ValueError("invalid data loader settings")
    roles = {k: set(map(str, protocol[k])) for k in ("fit", "selection", "calibration", "test_candidate")}
    if any(a & b for i, a in enumerate(roles.values()) for b in list(roles.values())[i+1:]):
        raise ValueError("house protocol overlaps")
    if not roles["fit"] or not roles["selection"]: raise ValueError("fit and selection houses must be nonempty")
    for house in roles["fit"] | roles["selection"]:
        if not house.isdigit() or not (raw_root / house / "zind_data.json").is_file():
            raise ValueError("missing or invalid layout training house: " + house)
    simplicity_file, weights = Path(simplicity_file).resolve(), Path(resnet_weights).resolve()
    if not simplicity_file.is_file() or content_hash(weights) != IMAGENET_RESNET50_SHA256:
        raise ValueError("simplicity labels or pinned ImageNet ResNet50 weights missing")
    if weights.name != "resnet50-0676ba61.pth" or weights.parent.name != "checkpoints":
        raise ValueError("pretrained file must be in the expected Torch Hub checkpoints directory")
    config = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    if not isinstance(config, dict): raise ValueError("invalid layout base config")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset"; dataset.mkdir()
    for house in sorted(roles["fit"] | roles["selection"]):
        (dataset / house).symlink_to(raw_root / house, target_is_directory=True)
    (dataset / "room_shape_simplicity_labels.json").symlink_to(simplicity_file)
    partition = {"train": sorted(roles["fit"]), "val": sorted(roles["selection"]), "test": []}
    write_json_atomic(dataset / "zind_partition.json", partition)
    config["TAG"] = "opening_benchmark_isolated"
    config["SEED"] = seed
    config.setdefault("DATA", {}).update(DIR=str(dataset), BATCH_SIZE=batch_size, NUM_WORKERS=num_workers)
    config.setdefault("TRAIN", {}).update(LOAD_CKPT=False, SCRATCH=False, RESUME_LAST=False)
    config.setdefault("CKPT", {}).update(ROOT=str(output / "checkpoints"), PYTORCH=str(weights.parent.parent))
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    result = {"schema_version": "opening-benchmark.layout-setup.v1", "status": "prepared_not_trained",
        "fit_houses": sorted(roles["fit"]), "selection_houses": sorted(roles["selection"]),
        "calibration_or_test_symlinked": False, "test_partition_empty": True,
        "base_config_sha256": content_hash(base_config), "generated_config_sha256": content_hash(config_path),
        "partition_sha256": content_hash(dataset / "zind_partition.json"),
        "simplicity_sha256": content_hash(simplicity_file), "imagenet_resnet50_sha256": content_hash(weights),
        "legacy_scratch_deletion_disabled": True, "legacy_checkpoint_load_disabled": True,
        "output_checkpoint_root": str(output / "checkpoints"), "training_started": False,
        "test_freshness_status": protocol.get("test_freshness_status", "unknown")}
    write_json_atomic(output / "setup_report.json", result)
    return result


def layout_provenance(setup_report_path, checkpoint, output):
    """Record a future checkpoint identity; origin still needs log review."""
    import json
    setup = json.loads(Path(setup_report_path).read_text(encoding="utf-8"))
    if setup.get("schema_version") != "opening-benchmark.layout-setup.v1": raise ValueError("invalid layout setup")
    path, root = Path(checkpoint).resolve(), Path(setup["output_checkpoint_root"]).resolve()
    path.relative_to(root)
    if not path.is_file() or Path(output).exists(): raise ValueError("missing checkpoint or existing provenance output")
    result = {"schema_version": "opening-benchmark.backbone-provenance.v1", "checkpoint_sha256": content_hash(path),
        "training_house_ids": setup["fit_houses"], "training_house_inventory_complete": True,
        "model_selection_house_ids": setup["selection_houses"], "model_selection_house_inventory_complete": True,
        "initialization_sha256": setup["imagenet_resnet50_sha256"],
        "evidence": [{"path": str(Path(setup_report_path).resolve()), "sha256": content_hash(setup_report_path)}],
        "status": "declaration_requires_training_log_and_checkpoint_review"}
    write_json_atomic(output, result)
    return result
