"""Variable numbers of views in the released PolyLayout multi-room inference.

Interfaces and inference order follow Hanning et al., PolyLayout (Apache-2.0),
https://github.com/ghanning/PolyLayout/tree/e4220b7/pixloc/pixlib/models
(layout_refiner, layout_optimizer and multi_room_optimizer). The sibling checkout
provides the network, costs, normal equations, solver and polygon operations.
This adapter changes batching and floating-point reduction order only.
"""
from copy import copy


def _pyramid(torch, extractor, images, device):
    """Extract all views in original order, staging unused scales in host memory."""
    levels = [dict() for _ in extractor.scales]
    for block in images.split(8):
        outputs = extractor({"image": block.to(device)})
        for name, maps in outputs.items():
            for level, values in zip(levels, maps):
                level.setdefault(name, []).append(values.cpu())
        del outputs
    return [{k: torch.cat(parts).unsqueeze(0) for k, parts in level.items()}
            for level in levels]


def _measurements(torch, model, level, camera, maps, device):
    """Perform the original guided sampling once per view and scale."""
    camera = camera.unsqueeze(0).to(device).scale(1 / model.extractor.scales[level])
    opt = model.optimizer[level]
    features = maps["feature_maps"].to(device)
    weights = maps["confidences"].to(device)
    pixels, visible = model.sample_points(weights, camera)
    samples, mask, _ = opt.interpolator(features, pixels)
    sample_weights = opt.interpolator(weights, pixels)[0]
    if model.conf.normalize_features:
        samples = torch.nn.functional.normalize(samples, dim=-1)
        features = torch.nn.functional.normalize(features, dim=2)
    return dict(camera=camera, p2D=camera.normalize(pixels), F=features,
                F_interp=samples, mask=mask & visible, Wf=weights,
                Wf_interp=sample_weights, E=maps["edge_maps"].to(device),
                We=maps["edge_confidences"].to(device))


def _room_solver(optimizer, index):
    """Select one room while retaining the full global parameter space.

    MultiRoomOptimizer.build_system looks up mapping row i for the i-th
    Jacobian. With a single-room Jacobian we put that room's row first.
    Keeping the other rows intact preserves num_params and all shared indices.
    Refresh on each call because simplification can change the plane mapping.
    """
    room = copy(optimizer)
    room.d_mapping = optimizer.d_mapping.roll(-index, dims=0)
    return room


def _point_blocks(views, points, channels, parameters):
    # Each point is compared to every destination view. Limit the two largest
    # intermediates, the feature Jacobian and the per-residual normal matrix.
    pairs = views * views
    step = max(1, min(400_000_000 // (pairs * channels * parameters),
                      180_000_000 // (pairs * parameters * parameters)))
    for start in range(0, points, step):
        yield slice(start, min(start + step, points))


def _optimize(torch, original, layout, padded, flat_poses, rooms):
    """Run one released multi-room optimizer, with ragged image terms."""
    opt = copy(original)
    # local_frame performs a mean, so it must see exactly the real poses.
    frame = original.local_frame(flat_poses.unsqueeze(0))
    opt.local_frame = lambda poses: frame

    def feature_system(polys, poses, cameras, pixels, features, samples,
                       masks, weights, sample_weights):
        gradient, hessian = 0, 0
        validity = []
        for i, camera in enumerate(cameras):
            room = _room_solver(opt, i)
            n = camera.shape[1]
            blocks = _point_blocks(n, pixels[i].shape[2], features[i].shape[2],
                                   polys.d.shape[-1] + 3)
            valid_room = []
            for s in blocks:
                # Slice only the sampled-point axis. Both camera axes remain
                # complete, including the author's exclusions for self-warps.
                g, h, valid = type(original).build_system_feat(
                    room, polys[i:i + 1], poses[i:i + 1, :n], camera,
                    pixels[i][:, :, s], features[i], samples[i][:, :, s],
                    masks[i][:, :, s], weights[i], sample_weights[i][:, :, s])
                gradient = gradient + g
                hessian = hessian + h
                valid_room.append(valid.reshape(n, n, -1))
            validity.append(torch.cat(valid_room, dim=-1).flatten())
        valid = torch.nn.utils.rnn.pad_sequence(validity, batch_first=True,
                                                 padding_value=False)
        return gradient, hessian, valid

    def edge_system(polys, poses, cameras, edges, weights):
        gradient, hessian = 0, 0
        for i, camera in enumerate(cameras):
            room = _room_solver(opt, i)
            g, h = type(original).build_system_edge(
                room, polys[i:i + 1], poses[i:i + 1, :camera.shape[1]],
                camera, edges[i], weights[i])
            gradient = gradient + g
            hessian = hessian + h
        return gradient, hessian

    # Instance-local dispatch. All iterations, damping, shared rotation, plane
    # parameters, vanishing points, perimeter and simplifications stay upstream.
    opt.build_system_feat = feature_system
    opt.build_system_edge = edge_system
    args = {name: [room[name] for room in rooms] for name in rooms[0]}
    return opt(dict(args, layout_init=layout, T_w2cam=padded["T_w2cam"],
                    l2D=padded["lines2D"], l2D_mask=padded["l2D_mask"]))[0]


def _geometry(d, conf, rows, seed, device):
    torch = d.torch
    poses = torch.cat([row["T_w2cam"] for row in rows])
    rotation = d.R_from_cams(poses, seed)
    width = max(row["T_w2cam"].shape[0] for row in rows)
    padded = []
    for row in rows:
        n = row["T_w2cam"].shape[0]
        if not n or n != row["image"].shape[0] or n != row["camera"].shape[0]:
            raise ValueError("Missing or inconsistent PolyLayout observations")
        # Repeat the first pose for the hull and containment operations, which
        # depend on the set of centers. Invalidate every extra line segment.
        idx = torch.arange(width)
        idx[n:] = 0
        item = {k: row[k][idx] for k in ("T_w2cam", "lines2D", "l2D_mask")}
        item["l2D_mask"][n:] = False
        item["layout_init"] = d.sample_layout(conf, row["T_w2cam"], seed, R=rotation).float()
        padded.append(item)
    return d.batch_to_device(d.collate(padded), device), poses.to(device)


def joint_forward(d, conf, model, inputs, seed, device="cuda"):
    """Return a batch of PolyLayout polygons in the input dictionary's room order.

    Each input is the CPU collate of one room's real perspective views. The
    caller supplies the released Stanford evaluation model and dependency bundle
    from experiments.polylayout_four_view.polylayout_backend._deps().
    """
    if (model.training or not model.conf.duplicate_optimizer_per_scale
            or model.conf.optimizer.name != "multi_room_optimizer"
            or model.conf.point_sampling != "guided" or conf.init_layout != "polygon_hull"):
        raise ValueError("Expected the released PolyLayout 2D-3D-Semantics evaluation setup")
    if not inputs:
        raise ValueError("At least one room is required")
    torch = d.torch
    rows = list(inputs.values())
    with torch.inference_mode():
        d.set_seed(seed)
        padded, poses = _geometry(d, conf, rows, seed, device)
        pyramids = [_pyramid(torch, model.extractor, row["image"], device) for row in rows]
        layout = padded["layout_init"]
        if model.conf.pre_optimize_vp:
            layout = model.optimize_vp(layout, padded["T_w2cam"], padded["lines2D"],
                                       padded["l2D_mask"])
        for level in reversed(range(len(model.extractor.scales))):
            rooms = [_measurements(torch, model, level, row["camera"], pyramid.pop(), device)
                     for row, pyramid in zip(rows, pyramids)]
            layout = _optimize(torch, model.optimizer[level], layout, padded, poses, rooms)
            del rooms
            if level and model.conf.split_layout_thr:
                layout = layout.split(model.conf.split_layout_thr, model.conf.split_layout_max_walls)
            layout = layout.detach()
        return layout
