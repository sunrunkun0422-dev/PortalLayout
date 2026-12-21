"""Mixed-view training must preserve camera identity and physical correspondence."""
import math
import torch

from portallayout.continuation import layout_runner as runner


def test_permutation_partner_axis_roll_and_gt_separation():
    w = 8
    corr = torch.arange(2*4*w*2*3*5).reshape(2,4,w,2,3,5).remainder(127).to(torch.int8)
    near = torch.arange(2*4*w).float().reshape(2,4,w)
    data = dict(near=near, centers=near[..., :2], corr=corr,
                gt=near+7, continuation=near+1, visual=near[..., None])
    for views in (2, 3, 4):
        ids = torch.tensor([1, 0])
        order = torch.tensor([[2, 0, 3, 1], [3, 1, 0, 2]])[:, :views]
        shifts = torch.tensor([[6, 0, 4, 1], [5, 1, 3, 4]])[:, :views]
        obs, labels = runner.batch(data, ids, order, shifts, train=True)
        assert not {"gt", "continuation", "crossing"}.intersection(obs)
        assert torch.equal(labels["gt"], obs["near"]+7)
        assert torch.equal(obs["visual"][...,0], obs["near"])
        assert obs["corr"].shape == (2, views, w, 2, views-1, 5)
        for b, uid in enumerate(ids.tolist()):
            for i, src in enumerate(order[b].tolist()):
                dsts = [v for v in order[b].tolist() if src != v]
                for j, dst in enumerate(dsts):
                    partner = [v for v in range(4) if v != src].index(dst)
                    expected = corr[uid,src,:,:,partner].roll(-int(shifts[b,i]),0)
                    actual = (obs["corr"][b,i,:,:,j].float()*127).round().to(torch.int8)
                    assert torch.equal(actual, expected)


def test_repeatable_mixed_view_epoch():
    def draws(micro, epoch):
        result = []
        for n, chunks in runner.epoch_batches(73, 123, epoch, "cpu", micro):
            assert n == sum(len(chunk[0]) for chunk in chunks)
            for ids, order, shifts in chunks:
                for i, o, s in zip(ids, order, shifts):
                    assert 2 <= len(set(o.tolist())) == len(s) <= 4
                    result.append((int(i),o.tolist(),s.tolist()))
        assert sorted(x[0] for x in result) == list(range(73))
        return result
    assert draws(2,1) == draws(3,1) != draws(2,2)


def test_resumed_optimizer_step_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    angle = torch.arange(256) * (math.pi / 128)
    rays = torch.stack([angle.cos(), angle.sin()], -1).expand(4, 4, -1, -1)
    near = torch.rand(4,4,256) + 1.
    data = dict(centers=torch.rand(4,4,2), rays=rays, near=near, far=near+.5,
                gt=near+.25, valid=torch.ones_like(near,dtype=torch.bool), prob=near*.25)
    def setup():
        model = runner.network("Z0")
        opt = torch.optim.AdamW(model.parameters(), lr=.0001)
        return model, opt, torch.cuda.amp.GradScaler(enabled=False)
    a = setup()
    runner.train_epoch(*a,data,"Z0",123,1,2,"cpu")
    saved = tmp_path/"last.pt"
    torch.save([a[0].state_dict(),a[1].state_dict(),torch.get_rng_state()],saved)
    losses = runner.train_epoch(*a,data,"Z0",123,2,2,"cpu")
    b = setup()
    model, opt, rng = torch.load(saved)
    b[0].load_state_dict(model)
    b[1].load_state_dict(opt)
    torch.set_rng_state(rng)
    assert losses == runner.train_epoch(*b,data,"Z0",123,2,2,"cpu")
    for x,y in zip(a[0].parameters(),b[0].parameters()):
        assert torch.equal(x,y)
