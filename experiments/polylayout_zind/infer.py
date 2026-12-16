"""Run the frozen ScanNet++ checkpoint with the official panoramic configuration."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

from zind import HERE, POLY, RUN, YAWS, K, SIZE, extract_images, pose, read, save, view_name, references
import numpy as np
import torch
from omegaconf import OmegaConf
sys.path[:0] = [str(POLY), str(HERE/'vendor/site'), str(HERE/'vendor/DeepLSD')]
from pixloc.pixlib.datasets.base_dataset import collate
from pixloc.pixlib.datasets.layout_sampling import R_from_cams, sample_layout
from pixloc.pixlib.datasets.line_segments import read_line_segments
from pixloc.pixlib.datasets.view import read_view
from pixloc.pixlib.extract_line_segments import extract_line_segments
from pixloc.pixlib.geometry import Camera, Pose
from pixloc.pixlib.utils.experiments import get_best_checkpoint, load_experiment
from pixloc.pixlib.utils.tensor import batch_to_device
from pixloc.pixlib.utils.tools import set_seed

CONFIG = POLY/'pixloc/pixlib/configs/eval_polylayout_2d3ds.yaml'
EXPERIMENT = 'polylayout_scannetpp_fine_tuned'
LSD = HERE/'vendor/deeplsd_md.tar'


def sha(path):
    with open(path, 'rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda:f.read(1048576), b''):
            digest.update(block)
        return digest.hexdigest()


def setup():
    torch.hub.set_dir(str(POLY/'outputs/torch/hub'))
    set_seed(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this run')
    cfg = OmegaConf.load(CONFIG)
    data = OmegaConf.merge(dict(grayscale=False, crop=None, pad=None), cfg.data)
    model = load_experiment(EXPERIMENT, cfg.model)
    model.load_state_dict(torch.load(get_best_checkpoint(EXPERIMENT), map_location='cpu',
                                     weights_only=False)['model'], strict=True)
    return data, model.eval().cuda()


def prepare(f, folder):
    views = folder/'views'
    segments = folder/'segments.npz'
    if not segments.exists():
        extract_images(f, views)
        raw = extract_line_segments(views, LSD, 100.)
        expected = {view_name(s,y) for pair in f['rooms'].values() for s in pair for y in YAWS}
        if set(raw) != expected or any(not np.isfinite(arr).all() for arr in raw.values()):
            raise ValueError('Incomplete or nonfinite DeepLSD output')
        tmp = folder/'segments.tmp.npz'
        np.savez(tmp, **raw)
        tmp.replace(segments)
    return views, segments


def room_data(pair, views, segments, conf, seed):
    camera = Camera.from_colmap(dict(model='PINHOLE', params=np.array([512.,512.,512.,512.]),
                                     width=SIZE, height=SIZE))
    inputs = []
    for st in pair:
        for yaw in YAWS:
            name = view_name(st,yaw)
            data = read_view(conf, views/name, camera, Pose.from_Rt(*pose(st,yaw)),
                             np.empty((0,3)), np.empty(0))
            lines, mask = read_line_segments(segments, name, 100, seed)
            data['lines2D'] = camera.normalize(lines-0.5).float()
            data['l2D_mask'] = torch.from_numpy(mask)
            inputs.append(data)
    return collate(inputs)


@torch.no_grad()
def predict(model, conf, inputs, seed):
    set_seed(seed)
    rotation = R_from_cams(torch.cat([d['T_w2cam'] for d in inputs]), seed)
    initialized = [dict(d, layout_init=sample_layout(conf,d['T_w2cam'],seed,R=rotation).float())
                   for d in inputs]
    data = batch_to_device(collate(initialized),'cuda')
    start = time.monotonic()
    result = model(data)['layout_opt'][-1]
    meshes = []
    for poly in result:
        verts, faces = poly.verts, poly.faces
        if not torch.isfinite(verts).all() or len(faces)==0:
            raise ValueError('Invalid predicted mesh')
        meshes.append(dict(verts=verts.cpu().tolist(), faces=faces.cpu().tolist()))
    return meshes, time.monotonic()-start


def run_floor(f, folder, model, conf, seed):
    folder.mkdir(parents=True, exist_ok=True)
    names = list(f['rooms'])
    outputs = {m:{} for m in ('independent','joint')}
    try:
        views, seg = prepare(f,folder)
        inputs = {r:room_data(f['rooms'][r],views,seg,conf,seed) for r in names}
    except Exception:
        error = dict(status='input_failed', error=traceback.format_exc())
        outputs = {m:{r:error for r in names} for m in outputs}
    else:
        for mode in outputs:
            groups = [[r] for r in names] if mode=='independent' else [names]
            for group in groups:
                try:
                    meshes, seconds = predict(model, conf, [inputs[r] for r in group], seed)
                    for r, mesh in zip(group,meshes):
                        outputs[mode][r] = dict(status='ok',mesh=mesh,group_seconds=seconds)
                except Exception:
                    error = dict(status='inference_failed', error=traceback.format_exc())
                    for r in group:
                        outputs[mode][r] = error
                gc.collect()
                torch.cuda.empty_cache()
    save(folder/'prediction.json',outputs)
    return outputs


def main(split, retry):
    dest=RUN/split
    manifest=read(dest/'manifest.json')
    lock=(dest/'inference.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    conf,model=setup()
    contract = dict(config=sha(CONFIG), manifest=sha(dest/'manifest.json'), weights=sha(get_best_checkpoint(EXPERIMENT)),
                    deeplsd_weights=sha(LSD), poly_commit=subprocess.check_output(['git','-C',str(POLY),'rev-parse','HEAD'],text=True).strip(),
                    deeplsd_commit=subprocess.check_output(['git','-C',str(HERE/'vendor/DeepLSD'),'rev-parse','HEAD'],text=True).strip(),
                    seed=1, source={n:sha(HERE/n) for n in ['infer.py','zind.py']}, torch=torch.__version__)
    if split=='test':
        if not (RUN/'pilot'/'geometry_check.json').is_file() or not (RUN/'pilot'/'overlays.png').is_file():
            raise ValueError('Pilot visual and projection checks required')
    stamp=dest/'contract.json'
    if stamp.exists() and read(stamp)!=contract:
        raise ValueError('Frozen contract differs')
    save(stamp,contract)
    for i,f in enumerate(manifest['floors']):
        folder=dest/f['house']/f['floor']
        path=folder/'prediction.json'
        outputs=read(path) if path.exists() else {}
        failed=any(v['status']!='ok' for rooms in outputs.values() for v in rooms.values())
        if not outputs or (retry and failed):
            outputs=run_floor(f,folder,model,conf,1+i)
        statuses={m:[v['status'] for v in rs.values()] for m,rs in outputs.items()}
        save(dest/'progress.json',dict(processed=i+1,total=len(manifest['floors']),floor=str(folder),statuses=statuses))
        print(i+1,f['house'],f['floor'],statuses,flush=True)
        if split=='pilot' and any(v!='ok' for row in statuses.values() for v in row):
            raise RuntimeError('Pilot failed. Inspect '+str(path))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['pilot','test'])
    p.add_argument('--retry',action='store_true')
    args=p.parse_args()
    main(args.split,args.retry)
