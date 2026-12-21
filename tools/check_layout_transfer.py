"""Run frozen RGB extraction, 3D feature matching and actual gradients on source rooms."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import torch

from portallayout.continuation import wall_features as features, layout_runner as runner
from portallayout.datasets import layout_rays


def main():
    model = features.frontend._models("cuda")[0].eval()
    uids = features.inputs.groups()["train"][:32]
    vis, corr = [], []
    start = monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (uid, obs, records) in enumerate(features.rooms("train", set(uids))):
            rgb = list(pool.map(features.decode, records))
            row = features.features(model, rgb, obs, records, "wide", "cuda", 64)
            vis.append(torch.from_numpy(row["visual"]))
            corr.append(torch.from_numpy(row["corr"]))
            if i in (0,7,31):
                print("RGB", i+1, uid, corr[-1].shape, corr[-1].float().std().item(),
                      "elapsed", monotonic()-start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
    _, data = runner.dataset("train", "Z1", None, "cuda", 8)
    data.update(visual=torch.stack(vis[:8]).cuda(), corr=torch.stack(corr[:8]).cuda())
    cross = layout_rays.prepare_crossings(uids[:8])
    data["crossing"] = torch.stack([torch.from_numpy(cross[u]) for u in uids[:8]]).cuda()
    for arm in ("Z3", "Z5", "Z6"):
        net = runner.network(arm).cuda()
        opt = torch.optim.AdamW(net.parameters())
        grad = torch.cuda.amp.GradScaler(init_scale=1024)
        loss = runner.train_epoch(net, opt, grad, data, arm, 123, 1, 2, "cuda")
        assert opt.state and all(torch.isfinite(p).all() for p in net.parameters())
        print("Passed", arm, loss, "scale", grad.get_scale())


if __name__ == "__main__":
    main()
