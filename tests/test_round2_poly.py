"""The new controls keep order, original coordinates, and independent room budgets."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from portallayout.evaluation import round2_poly as r
from portallayout.evaluation.benchmark_cases import read, save


def room():
    return dict(ids=["a","b","c","d"], views=[{"sha256":str(i)} for i in range(4)])


def pred():
    return dict(status="ok", contract="release", device="cuda", polygon=[[1, 1], [2, 1], [2, 2]],
                floor_m=0.,height_m=2.,mesh=dict(verts=[[1,1,0],[2,1,0],[2,2,0]],faces=[[0,1,2]]))


def test_native_b0_already_in_zind_frame_and_no_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(r,"FIRST",tmp_path)
    row = dict(uid="x",view_ids=room()["ids"],backend="release",
               B0=dict(prediction=pred(),metrics={"iou2d":1.}))
    save(tmp_path/"references/x.json",row)
    got = r.frozen_four("x",room(),"release")
    assert got["xy"]==pred()["polygon"] and got["vertices"]==pred()["mesh"]["verts"]
    assert "metrics" not in got and got["source"]=="B0"
    with pytest.raises(ValueError):
        r.frozen_four("x",dict(room(),ids=["b","a","c","d"]),"release")


def test_room_checkpoint_resume_and_changes(tmp_path):
    got = r.native_zind(pred())
    r.commit(tmp_path,"selection","x",2,room(),"a",got)
    load=lambda m,s:r.restore(tmp_path,"selection","x",2,m,s)
    assert load(room(),"a")==got
    assert r.restore(tmp_path,"selection","x",4,room(),"a") is None
    with pytest.raises(ValueError):
        load(room(),"b")
    with pytest.raises(ValueError):
        load(dict(room(),ids=list(reversed(room()["ids"]))),"a")
    path=r.checkpoint(tmp_path,"selection","x",2)
    data=read(path)
    data["prediction"]["xy"][0][0]=1000.
    save(path,data)
    with pytest.raises(ValueError):
        load(room(),"a")


def test_publish_only_requested_complete_budgets(tmp_path):
    rows = {u:room() for u in ("x","y")}
    for u,item in rows.items():
        r.commit(tmp_path,"test",u,4,item,"release",dict(status="ok"))
    r._publish(tmp_path,"test",rows,"release",362)
    assert set(read(tmp_path/"test_4.json"))==set(rows)
    assert not (tmp_path/"test_2.json").exists()
    assert read(tmp_path/"progress_test.json")["completed"]=={"2":0,"4":2}
    r._publish(tmp_path,"test",{"x":room()},"release",362)
    assert set(read(tmp_path/"test_4.json"))==set(rows)


def test_stanford_initializes_from_only_this_pair_separately_from_rng():
    log=[]
    poses=object()
    def collate(batch):
        if len(batch)==8:
            assert batch==list(range(8))
            return dict(T_w2cam=poses,image=batch)
        assert len(batch)==1 and "layout_gt" not in batch[0]
        return batch[0]
    def rotation(x,seed):
        assert x is poses
        log.append(("rotation",seed))
        return 7
    def init(conf,x,seed,R):
        assert R==7 and x is poses
        log.append(("init",seed))
        return SimpleNamespace(float=lambda:None)
    def forward(batch):
        assert "layout_init" in batch and "layout_gt" not in batch
        raise StopIteration
    deps=SimpleNamespace(set_seed=lambda seed:log.append(("rng",seed)),collate=collate,
                         R_from_cams=rotation,sample_layout=init,batch_to_device=lambda x,d:x,
                         torch=SimpleNamespace(inference_mode=nullcontext))
    with pytest.raises(StopIteration):
        r._stanford(deps,{},forward,[range(4),range(4,8)],dict(init_seed=4,seed=1),"cpu")
    assert log==[("rng",1),("rotation",4),("init",4)]
