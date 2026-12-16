"""Same prediction architecture, randomized order and optimization in all arms."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.polylayout_continuation.model import ContinuationModel, _mean
from portallayout.continuation.inputs import ROOT, read, digest
from portallayout.continuation.verify import targets

ARMS = ('backbone','interface','reliable','combined','shifted')


class ReliabilityModel(ContinuationModel):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__('T2')
        self.intervention = arm
        self.boundary = nn.Linear(128,1)

    def forward(self, batch):
        # Preserve the frozen trunk exactly, including its initialization.
        shared = []
        handle = self.readout[0].register_forward_hook(lambda m, args, result: shared.append(result))
        try:
            out = super().forward(batch)
        finally:
            handle.remove()
        out['interface'] = self.boundary(shared[0]).squeeze(-1).float()
        # Third readout was unused by the backbone. Recover its pre-softplus logit.
        x = (out['uncertainty']-.02).clamp_min(1e-7)
        neither = x + torch.log(-torch.expm1(-x))
        odds = out['logits']*.5
        # P(far | near or far) equals the original mixture sigmoid.
        out['classes'] = torch.stack([-odds, odds, neither],-1)
        return out

    def loss(self,batch,output):
        losses = super().loss(batch,output)
        valid = batch['valid'] & torch.isfinite(batch['gt']) & (batch['gt']>0)
        masks = targets(batch['near'],batch['far'],batch['gt'],valid)
        logp = output['classes'].log_softmax(-1)
        cls = sum(_mean(-logp[...,j],m) for j,m in enumerate(masks))
        cls = cls / sum(m.any().float() for m in masks).clamp_min(1)
        label = batch['continuation']
        pos,neg = valid & (label==1),valid & (label==0)
        logits = output['interface']
        aux = (_mean(F.softplus(-logits),pos)+_mean(F.softplus(logits),neg))
        aux = aux / (pos.any().float()+neg.any().float()).clamp_min(1)
        losses.update(reliability=cls,interface=aux)
        if self.intervention in ('reliable','combined','shifted'):
            losses['total'] = losses['total']+.1*cls
        if self.intervention in ('interface','combined','shifted'):
            losses['total'] = losses['total']+.5*aux
        return losses


def load_frozen(arm,seed,device):
    name = f'{arm}_{seed}'
    path = ROOT/'models'/name/'best.pt'
    record = read(ROOT/'freeze.json')[name]
    if digest(path)!=record['sha256']:
        raise ValueError('Changed weights '+name)
    obj = torch.load(path,map_location='cpu')
    cfg = obj['contract']
    if cfg['intervention']!=arm or cfg['seed']!=seed or obj['row']['epoch']!=record['best_epoch']:
        raise ValueError('Checkpoint identity mismatch')
    model = ReliabilityModel(arm)
    model.load_state_dict(obj['model'])
    return model.to(device).eval(),record['sha256']
