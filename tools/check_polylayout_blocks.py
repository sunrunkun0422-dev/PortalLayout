"""Re-evaluate three original single-room forwards with the 88-view memory fallback."""
from pathlib import Path
import gc
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portallayout.evaluation.polylayout_floor import OUT, SEED, DATA, HOUSE, read, save, backend, collated, provenance
from portallayout.evaluation.polylayout_blocks import blocked_forward


def main():
    d = backend._deps()
    from portallayout.evaluation.polylayout_score import footprint, planar_iou
    records = read(OUT/"inventory.json")
    meta = provenance(d)
    assert meta == read(OUT/"contract.json")
    conf, model = backend._model("cuda")
    report = {}
    for key in ["draw_single_01","all_single_03","all_single_07"]:
        baseline = read(OUT / "predictions" / (key+".json"))
        assert baseline["call"]["engine"] == "original"
        r,ids = next(iter(baseline["panos"].items()))
        views = {i:dict(v,image_path=DATA/HOUSE/v["image"]) for i in ids
                 for v in [records["poses_zind_m"][str(i)]]}
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            prepared = backend._prepare(d,conf,views,ids,Path(tmp),OUT/"lines",meta["contract"],SEED)
        sample = collated(d,prepared,{r:ids})
        with d.torch.inference_mode():
            poly = blocked_forward(d,conf,model,sample,SEED)[0]
            new = dict(verts=poly.verts.cpu().tolist(),faces=poly.faces.cpu().tolist())
        old = baseline["predictions"][r]["mesh"]
        a,b = d.np.array(new["verts"]),d.np.array(old["verts"])
        report[key] = dict(views=len(ids)*4,pano_ids=ids,room=r,faces_equal=new["faces"]==old["faces"],
                           footprint_iou=planar_iou(footprint(new),footprint(old)),
                           max_vertex_delta_m=float(abs(a-b).max()) if a.shape==b.shape else None,
                           mesh=new)
        print(key, report[key]["footprint_iou"],report[key]["max_vertex_delta_m"],flush=True)
        gc.collect()
        d.torch.cuda.empty_cache()
    save(OUT/"blocked_check.json",report)


if __name__=="__main__":
    main()
