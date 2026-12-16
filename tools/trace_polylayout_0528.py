"""Compare equal-sized 18-panorama original and variable-view solver calls on identical tensors."""
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from portallayout.evaluation.polylayout_floor import OUT, ARCHIVE, OLD, HOUSE, FLOOR, SEED, backend, save, read, original
from portallayout.evaluation.polylayout_joint import joint_forward


def compare():
    d = backend._deps()
    torch, np = d.torch,d.np
    from pixloc.pixlib.models.multi_room_optimizer import MultiRoomOptimizer
    conf,model = backend._model("cuda")
    saved=ARCHIVE / HOUSE / FLOOR
    loader=object.__new__(d._Dataset)
    loader.root = saved
    loader.conf=d.OmegaConf.merge(conf,dict(image_subpath="persp/rgb",pose_subpath="persp/pose"))
    inputs={r:d.collate([loader._read_view("",Path(c["path"]).name,SEED) for c in cams])
            for r,cams in read(saved/"input_cameras.json").items()}
    old_step=MultiRoomOptimizer.step
    old_sample=model.sample_points
    old_vp=model.optimize_vp
    baseline=read(OLD/"prediction.json")["joint"]
    def get_trace(forward):
        steps, points, vp = [], [], []
        def trace(opt,g,H,lambda_,*args,**kwargs):
            dr,dd=old_step(opt,g,H,lambda_,*args,**kwargs)
            steps.append(dict(g=g.cpu(),H=H.cpu(),dr=dr.cpu(),dd=dd.cpu()))
            return dr,dd
        def vp_hook(*args):
            out=old_vp(*args)
            vp.append(out._data.cpu())
            return out
        def sample(w,c):
            pixels,valid=old_sample(w,c)
            points.extend(pixels.cpu())
            return pixels,valid
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(patch.object(MultiRoomOptimizer,"step",trace))
            stack.enter_context(patch.object(model,"sample_points",sample))
            stack.enter_context(patch.object(model,"optimize_vp",vp_hook))
            prediction=forward(d,conf,model,inputs,SEED)
            same=[np.array_equal(p.verts.cpu().numpy(),baseline[r]["mesh"]["verts"])
                  for r,p in zip(inputs,prediction)]
            print(forward.__name__,"exact archived meshes",sum(same),"solver steps",len(steps),flush=True)
        return steps,points,vp[0],same

    a,pa,va,sa=get_trace(original)
    torch.cuda.empty_cache()
    b,pb,vb,sb=get_trace(joint_forward)
    trace=[]
    for i,(s,t) in enumerate(zip(a,b)):
        row={"step":i+1}
        for k in s:
            if s[k].shape!=t[k].shape:
                row[k]=None
            else:
                diff=(s[k]-t[k]).abs()
                row[k]=dict(abs_max=float(diff.max()),base_abs_max=float(s[k].abs().max()),
                            rel_l2=float(torch.linalg.vector_norm(diff)/(torch.linalg.vector_norm(s[k])+1e-12)))
        trace.append(row)
    diff=dict(original_exact=sum(sa),adapted_exact=sum(sb),
              initial_after_vp_exact=torch.allclose(va,vb,atol=0,rtol=0,equal_nan=True),
              point_differences_per_level_room=[int((x!=y).any(-1).sum()) for x,y in zip(pa,pb)],
              steps=trace)
    save(OUT/"solver_check.json",diff)
    print("sample point differences",diff["point_differences_per_level_room"])
    print("first numerical difference",next((s for s in trace if s["g"] is None or s["g"]["abs_max"] or s["H"]["abs_max"]),None))


if __name__=="__main__":
    compare()
