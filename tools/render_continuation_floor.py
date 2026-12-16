"""Case-only inference with frozen continuation weights and known ZInD poses."""
import argparse
import csv
import json
from pathlib import Path

import torch

if __name__ == "__main__" and torch.cuda.is_available():
    torch.cuda.init()

import numpy as np
from shapely.geometry import Polygon, shape, mapping
from shapely.ops import unary_union

from experiments.polylayout_four_view import dataset, frontend
from experiments.polylayout_continuation.common import (ROOT, INPUTS, digest, save_json, to_tensors)
from experiments.polylayout_continuation.data import _inputs
from experiments.polylayout_continuation.evaluate import load_model
from experiments.polylayout_continuation.geometry import solve
from experiments.polylayout_continuation.topology import reconsider
from experiments.polylayout_continuation.train import predict

PROJECT = dataset.PROJECT
MODELS = {"T1":"T1_123", "T2":"T2_123", "T3":"T3_123", "T4":"T4_123",
          "D":"T3_decoupled_123", "V":"T4_123_visual"}


def read(path):
    return json.loads(path.read_text())


def historical(house):
    folder = PROJECT / "experiments" / f"polylayout_{house}_floor01"
    gt, pairs, preds = {}, {}, {"independent": {}, "joint": {}}
    files = []
    if house == "0528":
        files = [folder / "geometry" / (name+".geojson") for name in ("gt", *preds)]
        for path in files:
            for f in read(path)["features"]:
                prop = f["properties"]
                k = prop["room_id"][-2:]
                if path.stem == "gt":
                    gt[k] = shape(f["geometry"])
                    pairs[k] = [Path(p).stem.split("_")[-1] for p in prop["panorama_paths"]]
                else:
                    preds[path.stem][k] = shape(f["geometry"])
    else:
        files = [folder / p for p in ("gt_rooms.geojson","predicted_rooms.geojson","room_metrics.csv")]
        for f in read(files[0])["features"]:
            gt[f["properties"]["room_id"][-2:]] = shape(f["geometry"])
        for f in read(files[1])["features"]:
            p = f["properties"]
            preds[p["mode"]][p["room_id"][-2:]] = shape(f["geometry"])
        with files[2].open() as stream:
            for r in csv.DictReader(stream):
                pairs[r["room_id"][-2:]] = r["panorama_ids"].split()
    return gt, pairs, preds, files


def load_views(house):
    views, source = {}, {}
    with (dataset.MANIFEST/"all_rooms.jsonl").open("rb") as data:
        for line in (dataset.MANIFEST/"room_index.jsonl").read_text().splitlines():
            idx = json.loads(line)
            if not idx["uid"].startswith(house+"/floor_01/"):
                continue
            data.seek(idx["offset"])
            record=json.loads(data.read(idx["length"]))
            room = idx["uid"][-2:]
            views[room] = sorted(dataset._views(record), key=lambda v:int(v["id"][5:]))
            source[room] = Polygon(record["room_polygon"])
    return views, source


def extract(views, device):
    # The four-image frontend processes each panorama independently.
    features = []
    _, head = frontend._models(device)
    def capture(_module, inputs):
        features.append(inputs[0].transpose(1,2).half().cpu().numpy()[0])
    handle = head.output.register_forward_pre_hook(capture)
    output = {}
    try:
        for i in range(0,len(views),4):
            pack = views[min(i,len(views)-4):min(i+4,len(views))]
            features.clear()
            obs = frontend.predict(pack, device)
            batch = _inputs(pack, obs)
            batch["visual"] = np.stack(features)
            for j,v in enumerate(pack):
                output[v["id"]] = {k:a[j] for k,a in batch.items()}
    finally:
        handle.remove()
    return output


def estimate(model, obs, device):
    # Retain each camera once. Above 4 cameras the context is its nearest 3.
    c = obs["centers"]
    if len(c)<=4:
        windows = np.arange(len(c))[None,:]
    else:
        windows = np.argsort(np.linalg.norm(c[:,None]-c[None],axis=-1),axis=1,kind="stable")[:,:4]
        assert np.array_equal(windows[:,0],np.arange(len(c)))
    keys = INPUTS + (("visual",) if model.visual_dim else ())
    batch = to_tensors([{k:obs[k][idx] for k in keys} for idx in windows], keys, device)
    dep,w = predict(model,batch,16)
    return (dep[0],w[0]) if len(c)<=4 else (dep[:,0],w[:,0])


def iou(a,b):
    return a.intersection(b).area / a.union(b).area


def evaluate(gt, predictions):
    union = unary_union(list(predictions.values()))
    ref = unary_union(list(gt.values()))
    covered = unary_union([gt[k] for k in predictions])
    vals = {k:iou(p,gt[k]) for k,p in predictions.items()}
    return dict(floor_iou=iou(union,ref), covered_iou=iou(union,covered),
                mean_present=float(np.mean(list(vals.values()))), rooms=len(vals), total=len(gt),
                missed_m2=ref.difference(union).area, extra_m2=union.difference(ref).area,
                excess_overlap_m2=max(0.,sum(p.area for p in predictions.values())-union.area),
                room_iou={k:vals.get(k) for k in gt})


def main(house, device):
    gt, pairs, prior, paths = historical(house)
    views, source = load_views(house)
    assert sorted(gt)==sorted(views)==sorted(pairs) and all(iou(gt[k],source[k])>.999999 for k in gt)
    output = PROJECT/"deliverables"/("layout_case_"+house)
    output.mkdir(exist_ok=True,parents=True)
    cameras = {v["id"]:v for room in views.values() for v in room}
    assert len(cameras)==sum(map(len,views.values()))
    if house=="0528":
        for f in read(paths[0])["features"]:
            prop=f["properties"]
            for id_,xyz in zip(pairs[prop["room_id"][-2:]],prop["camera_xyz_m"]):
                v=cameras["pano_"+id_]
                np.testing.assert_allclose([*v["center"],v["camera_height_m"]],xyz,atol=1e-6)
    frozen = {**read(ROOT/"freeze_all.json"), **read(ROOT/"freeze_decoupled.json")}
    for name in MODELS.values():
        assert digest(ROOT/"models"/name/"best.pt")==frozen[name]["sha256"]
    print(house, "extracting", len(cameras), "views",flush=True)
    features = extract(list(cameras.values()),device)
    models = {m:load_model(ROOT,name,device) for m,name in MODELS.items()}
    meta=dict(house=house, floor="floor_01", seed=123, device=device,
              coordinates="ZInD XY m, calibrated cameras and known complete-room membership",
              frontend=frontend.CHECKPOINT_SHA256, models={m:frozen[n] for m,n in MODELS.items()},
              historical={str(p.relative_to(PROJECT)):digest(p) for p in paths},
              code={str(p.relative_to(PROJECT)):digest(p) for p in [Path(__file__).resolve(),
                    Path(frontend.__file__),*[ROOT.parent.parent/(m+".py") for m in ("model","geometry","topology","train")]]},
              images={i:dict(xy=v["center"],yaw=v["rotation"],height=v["camera_height_m"],
                             rgb=digest(Path(v["image_path"]))) for i,v in cameras.items()})
    save_json(output/"provenance.json",meta)
    for protocol in ("pairs","all"):
        chosen = ({k:["pano_"+i for i in ids] for k,ids in pairs.items()} if protocol=="pairs"
                  else {k:[v["id"] for v in vs] for k,vs in views.items()})
        preds = {"gt":gt, **(prior if protocol=="pairs" else {})}
        reviews,failures = {},{}
        for k,ids in chosen.items():
            if len(ids)<2:
                failures[k]="fewer than two cameras"
                continue
            assert set(ids)<=set(v["id"] for v in views[k])
            obs = {key:np.stack([features[i][key] for i in ids]) for key in features[ids[0]]}
            for method in ["B3",*models]:
                arm = MODELS[method].split("_")[0] if method in models else "B3"
                if method=="B3":
                    depth, weight=obs["far"],np.ones_like(obs["far"])
                else:
                    depth,weight=estimate(models[method],obs,device)
                fit=solve(obs,arm,depth,weight)
                items={method:fit}
                if method in ("B3","T2","T3","T4","D"):
                    alt=reconsider(obs,arm,depth,weight,fit)
                    items[method+"_review"]=alt
                    reviews.setdefault(method,{})[k]=alt.get("diagnostics",{}).get("review")
                for key,row in items.items():
                    group=preds.setdefault(key,{})
                    if row["status"]!="ok":
                        failures[key+"/"+k]=row.get("reason")
                        continue
                    group[k]=Polygon(row["polygon"])
        scores={key:evaluate(gt,group) for key,group in preds.items() if key!="gt"}
        case=dict(protocol=protocol,selected=chosen,reviews=reviews,failures=failures,
                  scores=scores,geometry={m:{k:mapping(poly) for k,poly in group.items()} for m,group in preds.items()})
        save_json(output/(protocol+".json"),case)
        print(protocol,failures,[(m,round(v["floor_iou"]*100,2),v["rooms"]) for m,v in scores.items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("house",choices=["0528","0880"])
    parser.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    args=parser.parse_args()
    main(args.house,args.device)
