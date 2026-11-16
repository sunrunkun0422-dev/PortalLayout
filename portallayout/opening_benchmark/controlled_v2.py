"""Controlled opening ablations, candidate selection, and auditable budgets.

No data labels enter the model or candidate-generation interfaces.
"""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from .adapters import probability_candidates
from .circular import CircularInterval, circular_iou
from .fused_model import FusedOpeningModel
from .metrics import instance_assignment
from .model import masked_opening_loss

# None means disable that branch; scores from different branches remain distinct.
DENSE_THRESHOLDS = (.5, .7, .8, .9, .95, .975, .99, None)
CENTER_THRESHOLDS = (None, .5, .7, .8, .9, .95, .975, .99)
NMS_THRESHOLDS = (.5, .65, .8)

class ControlledOpeningModel(FusedOpeningModel):
    """E1: dense head; E2: dense + center; E3: E2 + residual fusion."""
    def __init__(self, variant, **kwargs):
        if variant not in ('E1', 'E2', 'E3'):
            raise ValueError('unknown controlled variant')
        super().__init__(mode='visual_structure_geometry' if variant == 'E3' else 'legacy', **kwargs)
        self.variant = variant
        # The single-image object representation is deliberately excluded.
        for name, parameter in self.named_parameters():
            if name.startswith(('encoder.', 'object_score.', 'object_boundary.')):
                parameter.requires_grad_(False)
            elif variant != 'E3' and name.startswith(('spatial_projection.', 'visual.', 'structure.', 'geometry.', 'gates', 'residual_logits.')):
                parameter.requires_grad_(False)
            elif variant == 'E1' and name.startswith(('base.', 'center.', 'center_offset.', 'width.')):
                parameter.requires_grad_(False)

    def forward(self, feature_1d, feature_2d, depth_enclosed, depth_extended, height_ratio):
        output = super().forward(feature_1d, feature_2d, depth_enclosed, depth_extended, height_ratio)
        # Preserve the original A dense-head semantics even for zero depths.
        # The historic fused forward intentionally neutralizes invalid depths;
        # leaving that alteration in E1/E2 would confound the ablation.
        paired = (torch.isfinite(depth_enclosed) & torch.isfinite(depth_extended) &
                  (depth_enclosed.abs() > 1e-6) & (depth_extended.abs() > 1e-6))
        if not bool(paired.all()):
            original = self.legacy(feature_1d, depth_enclosed, depth_extended)['opening_logits']
            if self.variant == 'E3':
                one = torch.ones_like(depth_enclosed)
                safe_enclosed = torch.where(paired, depth_enclosed.abs(), one)
                safe_extended = torch.where(paired, depth_extended.abs(), one)
                neutral = self.legacy(feature_1d, safe_enclosed, safe_extended)['opening_logits']
                neutral = neutral + (~paired).to(feature_1d.dtype) * (self.legacy.prior_strength / 2)
                logits = original + output['opening_logits'] - neutral
            else:
                logits = original
            output['opening_logits'] = logits
            output['opening_probability'] = torch.sigmoid(logits)
        return output


def controlled_loss(model, batch, device):
    keys = ('feature_1d','feature_2d','enclosed','extended','ratio','target','center','width','offset','regvalid')
    x = {key: batch[key].to(device, non_blocking=True) for key in keys}
    output = model(x['feature_1d'], x['feature_2d'], x['enclosed'], x['extended'], x['ratio'])
    mask = masked_opening_loss(output['opening_logits'], x['target'], torch.ones_like(x['target'],dtype=torch.bool))['loss_total']
    total = mask
    if model.variant != 'E1':
        center = F.binary_cross_entropy_with_logits(output['center_logits'], x['center'], pos_weight=x['center'].new_tensor(32.))
        active = x['regvalid']
        width = F.smooth_l1_loss(output['width'][active]*256, x['width'][active]*256) if active.any() else output['width'].sum()*0
        offset = F.smooth_l1_loss(output['center_offset'][active], x['offset'][active]) if active.any() else output['center_offset'].sum()*0
        total = total + center + .05*width + offset
    return total, output


def controlled_candidates(probability, center_probability=None, width=None, offset=None,
                          dense_threshold=.7, center_threshold=None, nms_iou=.8):
    if dense_threshold is None and center_threshold is None:
        raise ValueError('at least one candidate branch must be enabled')
    if not 0 < float(nms_iou) <= 1:
        raise ValueError('invalid nms threshold')
    p = np.asarray(probability, dtype=np.float64)
    if p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid dense probabilities')
    raw = []
    if dense_threshold is not None:
        items, dropped = probability_candidates(p, dense_threshold, min_width=2)
        for item in items:
            item['candidate_source'] = 'dense_component'
        raw.extend(items)
    else:
        dropped = []
    if center_threshold is not None:
        c,w,off = (np.asarray(v,dtype=np.float64) for v in (center_probability,width,offset))
        if any(v.shape != p.shape or not np.isfinite(v).all() for v in (c,w,off)) or np.any((c<0)|(c>1)) or np.any((w<=0)|(w>=1)) or not 0<=center_threshold<=1:
            raise ValueError('invalid center predictions')
        peaks = np.flatnonzero((c>=center_threshold)&(c>np.roll(c,1))&(c>=np.roll(c,-1)))
        for i in peaks:
            mid = ((i+.5+off[i])/len(p))%1.; iv=CircularInterval((mid-w[i]/2)%1.,(mid+w[i]/2)%1.)
            raw.append({'candidate_id':'center_{}'.format(i),**iv.as_dict(),'category':'unknown',
                        'score':float(c[i]),'candidate_source':'center_width',
                        'raw_coordinates':{'center_token':int(i),'width_turns':float(w[i]),'offset_tokens':float(off[i])}})
    # Probability/center scores are not assumed calibrated; thresholds are calibrated independently.
    raw.sort(key=lambda item:(-item['score'],item['candidate_id']))
    kept=[]
    for item in raw:
        other=next((old for old in kept if circular_iou(CircularInterval.from_record(item),CircularInterval.from_record(old))>=nms_iou),None)
        if other is None:kept.append(item)
        else:dropped.append(dict(item,reason='circular_nms',retained_id=other['candidate_id']))
    return {'candidates':kept,'before_dedup':raw,'dropped':dropped}


def dense_record(model, batch, output):
    p=torch.sigmoid(output['opening_logits']).detach().cpu().numpy()
    cp=torch.sigmoid(output['center_logits']).detach().cpu().numpy()
    w=output['width'].detach().cpu().numpy();off=output['center_offset'].detach().cpu().numpy()
    return [{'pano_id':uid,'status':'ok','probability':p[i].tolist(),'center_probability':cp[i].tolist(),
             'width':w[i].tolist(),'offset':off[i].tolist()} for i,uid in enumerate(batch['pano_id'])]


def evaluate_rows(labels, records, ids, dense_threshold, center_threshold, nms_iou, iou=.5):
    counts=Counter();per=[]
    for uid in ids:
        label, rec = labels[uid], records[uid]
        items=controlled_candidates(rec['probability'],rec.get('center_probability'),rec.get('width'),rec.get('offset'),dense_threshold,center_threshold,nms_iou)['candidates']
        truth=[g for g in label.get('instances',[]) if g.get('category') in ('door','opening')]
        matches=instance_assignment(truth,items,iou); hits={m['instance_id'] for m in matches}
        counts.update(images=1,candidates=len(items),unmatched=len(items)-len(matches))
        for g in truth:
            category=g['category'];counts[category+'_gt']+=1;counts[category+'_tp']+=int(g['instance_id'] in hits)
            if CircularInterval.from_record(g).width*360 < 5.625:
                counts['narrow_gt']+=1;counts['narrow_tp']+=int(g['instance_id'] in hits)
        per.append({'pano_id':uid,'house_id':label['house_id'],'matches':matches,'candidates':items})
    ratio=lambda a,b:float(a)/b if b else None
    result=dict(counts);result.update(joint_recall=ratio(counts['door_tp']+counts['opening_tp'],counts['door_gt']+counts['opening_gt']),
        door_recall=ratio(counts['door_tp'],counts['door_gt']),opening_recall=ratio(counts['opening_tp'],counts['opening_gt']),
        narrow_recall=ratio(counts['narrow_tp'],counts['narrow_gt']),candidates_per_image=ratio(counts['candidates'],counts['images']),
        unmatched_per_image=ratio(counts['unmatched'],counts['images']))
    return result,per


def select_workpoints(labels, records, salve, variant, budgets=None, return_scans=False):
    if set(labels)!=set(records) or set(labels)!=set(salve):raise ValueError('prediction identities differ')
    available=('ok','no_candidates');ids=sorted(u for u in labels if records[u]['status'] in available and salve[u]['status'] in available)
    coverage={'model':dict(Counter(v['status'] for v in records.values())), 'C':dict(Counter(v['status'] for v in salve.values()))}
    if not ids:return {'status':'no_common_images','coverage':coverage,'workpoints':{}}
    c_budget=sum(len(salve[u].get('candidates',[])) for u in ids)/len(ids)
    budgets=budgets or {'equal_C':c_budget,'high_recall':4.0}
    scans=[]
    centers=(None,) if variant=='E1' else CENTER_THRESHOLDS
    for dt in DENSE_THRESHOLDS:
        for ct in centers:
            if dt is None and ct is None:continue
            for nt in NMS_THRESHOLDS if ct is not None and dt is not None else (.8,):
                result,_=evaluate_rows(labels,records,ids,dt,ct,nt)
                scans.append({'dense_threshold':dt,'center_threshold':ct,'nms_iou':nt,**result})
    selected={}
    for name,budget in budgets.items():
        feasible=[x for x in scans if x['candidates_per_image']<=budget+1e-12]
        if not feasible:selected[name]={'status':'infeasible','budget':budget};continue
        best=min(feasible,key=lambda x:(-(x['joint_recall'] if x['joint_recall'] is not None else -1), x['unmatched_per_image'],x['candidates_per_image'],str(x['dense_threshold']),str(x['center_threshold']),x['nms_iou']))
        selected[name]={'status':'selected','budget':budget,**best}
    out={'status':'complete','images':len(ids),'coverage':coverage,'salve_candidate_budget':c_budget,'workpoints':selected}
    if return_scans:out['scans']=scans
    return out
