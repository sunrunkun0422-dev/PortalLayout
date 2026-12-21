"""Extract corrected metric support from the *frozen* depth heads, without changing weights."""
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import inputs, layout_runner


def load_models(source, arms, device, seeds=inputs.SEEDS):
    previous = inputs.read(source/"run.json")
    for filename, expected in previous["source"].items():
        if inputs.digest(Path(filename)) != expected:
            raise ValueError("Round-one source changed: "+filename)
    models = {}
    for arm in arms:
        for seed in seeds:
            name = f"{arm}_{seed}"
            folder = source/"visual"/name
            metadata = inputs.read(folder/"complete.json")
            spec = inputs.read(folder/"contract.json")
            if (metadata["sha256"] != inputs.digest(folder/"best.pt") or
                    (metadata["epochs"], spec["n_train"], spec["n_val"], spec["limit"]) != (60,1722,103,None)):
                raise ValueError("Unverified checkpoint "+name)
            model = layout_runner.network(arm)
            model.load_state_dict(torch.load(folder/"best.pt",map_location="cpu")["model"])
            models[name] = model.to(device).eval()
    return models


@torch.no_grad()
def posterior(model, obs):
    """Expose the raw conditional offsets; the discrete bin centres alone are not the support."""
    residuals = []
    hook = model.readout.register_forward_hook(lambda _, args, out: residuals.append(out[...,4].float()))
    try:
        output = model(obs)
    finally:
        hook.remove()
    mass = output["stop_mass"]
    support = residuals[0].reshape_as(mass)+output["grid"]
    expectation = (mass*support).sum(-1).clamp_min(.03)
    if not torch.allclose(expectation,output["depth"],atol=1e-6,rtol=1e-6):
        raise ValueError("Corrected posterior does not reproduce the frozen head")
    return dict(mass=mass, support=support, depth=output["depth"])


def predict_batch(models, samples, views, device):
    """Input feature order and directed partner indexing match the first-round evaluation."""
    keys = inputs.old.INPUTS
    data = inputs.old.to_tensors(samples,keys,device)
    for key in ("visual","corr"):
        data[key] = torch.from_numpy(np.stack([s[key] for s in samples])).to(device)
    ids = torch.arange(len(samples),device=device)
    order = torch.arange(views,device=device).expand(len(samples),-1)
    obs,_ = layout_runner.batch(data,ids,order,torch.zeros_like(order))
    result = [{} for _ in samples]
    for name,model in models.items():
        arrays = {k:v.cpu().numpy() for k,v in posterior(model,obs).items()}
        for i,row in enumerate(result):
            row[name] = {k:v[i] for k,v in arrays.items()}
    return result
