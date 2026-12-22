"""Evaluate rotation, reflection, brightness and contrast relations."""

import torch

import worldrep.experiments.internal.representation.distributed as ddp
from worldrep.data.controlled.representation import LeJEPAData
from worldrep.experiments.internal.metrics import choose_indices
from worldrep.experiments.internal.metrics import readout
from worldrep.experiments.internal.metrics import weighted_feature_gram
from worldrep.experiments.internal.metrics import occupancy_mse
from worldrep.experiments.internal.metrics import content_check
from worldrep.common.provenance import source_hashes
from worldrep.experiments.internal.representation.objectives import zero_order_objective
from worldrep.experiments.internal.representation.metrics import category_probe
from worldrep.data.controlled.dataset import ControlledImageNet
from worldrep.data.controlled.dataset import collate_worlds
from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import SamplingMap
from worldrep.data.controlled.protocol import apply_word
from worldrep.data.controlled.protocol import render
from worldrep.data.controlled.protocol import warp
from worldrep.data.controlled.protocol import make_batch
from worldrep.methods.vision.relations import OperatorMoments
from worldrep.experiments.internal.metrics import per_original_risk
from worldrep.experiments.internal.metrics import per_original_rgb
from worldrep.experiments.internal.metrics import paired_interval
from worldrep.experiments.internal.metrics import carrier_channel_spectrum
from worldrep.experiments.internal.metrics import orthogonal_norm_lower_bound
from worldrep.experiments.internal.validity import word_world
from worldrep.experiments.internal.validity import compose_matrix


WORDS = (
    ("ROT_2", (P.ROT,) * 2),
    ("ROT_3", (P.ROT,) * 3),
    ("ROT_4", (P.ROT,) * 4),
    ("MIRROR_2", (P.MIRROR,) * 2),
    ("ROT_MIRROR", (P.ROT, P.MIRROR)),
    ("MIRROR_ROT", (P.MIRROR, P.ROT)),
    ("MIRROR_ROT_MIRROR", (P.MIRROR, P.ROT, P.MIRROR)),
    ("BRIGHTNESS_2", (P.BRIGHTNESS,) * 2),
    ("CONTRAST_2", (P.CONTRAST,) * 2),
    ("ROT_BRIGHTNESS", (P.ROT, P.BRIGHTNESS)),
    ("MIRROR_BRIGHTNESS", (P.MIRROR, P.BRIGHTNESS)),
    ("BRIGHTNESS_MIRROR", (P.BRIGHTNESS, P.MIRROR)),
    ("MIRROR_CONTRAST", (P.MIRROR, P.CONTRAST)),
    ("BRIGHTNESS_CONTRAST", (P.BRIGHTNESS, P.CONTRAST)),
    ("CONTRAST_BRIGHTNESS", (P.CONTRAST, P.BRIGHTNESS)),
)


def percent_gain(base, risk):

    return 100 * (base - risk) / base if base > 1e-8 else None


@torch.no_grad()
def extract(model, dataset, indices, device, *, primitives=tuple(P), source_word=()):
    """Encode matched intervention endpoints rendered from each original."""
    mode = model.training
    model.eval()
    layer, size = model.carrier_layer, dataset.cfg["train"]["micro_batch_size"]
    fields = (
        "source",
        "target",
        "aligned",
        "valid",
        "source_valid",
        "grid",
        "source_truth",
        "truth",
        "boxes",
    )
    banks = {g: {k: [] for k in fields} for g in primitives}
    identities = []
    try:
        for start in range(0, len(indices), size):
            contexts = []
            for i in indices[start : start + size]:
                image, state, action, _, boxes = dataset.world(i)
                state = apply_word(state, source_word, dataset.protocol)
                source = render(image, state, dataset.protocol, boxes)
                acted = render(image, state.act(action), dataset.protocol, boxes)
                contexts.append(
                    (
                        image,
                        state,
                        action,
                        boxes,
                        source,
                        acted,
                        dataset.records[i]["id"],
                    )
                )
            source_tokens = model(torch.cat([x[4][0] for x in contexts]).to(device))
            for g in primitives:
                samples = [
                    make_batch(
                        image,
                        state,
                        action,
                        torch.tensor([int(g)]),
                        dataset.protocol,
                        boxes,
                        (identity,),
                        dataset.split,
                        require_object_visibility=False,
                        source_render=source,
                        action_render=acted,
                    )
                    for image, state, action, boxes, source, acted, identity in contexts
                ]
                b = collate_worlds(samples).to(device)
                target = model(b.og)
                mapping = b.intervention_query.mapping
                values = dict(
                    source=source_tokens,
                    target=target,
                    aligned=warp(source_tokens, mapping, model.patch_hw),
                    valid=mapping.valid,
                    source_valid=b.pullback.valid,
                    grid=mapping.grid,
                    source_truth=b.outcome0,
                    truth=b.outcomeg,
                    boxes=b.boxes_available,
                )
                for key, value in values.items():
                    banks[g][key].append(value.cpu())
            identities.extend(x[-1] for x in contexts)
        result = {}
        for g, bank in banks.items():
            pack = {k: torch.cat(v) for k, v in bank.items()}
            for key in ("source", "target", "aligned"):
                pack[key] = {layer: pack[key]}
            pack.update(ids=identities, split=dataset.split)
            result[g] = pack
        return result
    finally:
        model.train(mode)


def gather_extracted(local):
    """Gather feature banks on rank zero in global original order."""
    if not ddp.active():
        return local
    groups = [None] * ddp.size() if ddp.leader() else None
    torch.distributed.gather_object(local, groups, dst=0)
    result, error = None, None
    if ddp.leader():
        try:
            result = merge_extracted(groups)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
    error = ddp.broadcast(error)
    if error:
        raise ValueError(error)
    return result


def merge_extracted(groups):
    """Concatenate ordered feature shards."""
    local = groups[0]
    result = {}
    for primitive, pack in local.items():
        merged = {}
        for key, value in pack.items():
            values = [group[primitive][key] for group in groups]
            if isinstance(value, dict):
                merged[key] = {
                    layer: torch.cat([item[layer] for item in values])
                    for layer in value
                }
            elif isinstance(value, torch.Tensor):
                merged[key] = torch.cat(values)
            elif key == "ids":
                merged[key] = sum(values, [])
            elif key == "split" and len(set(values)) == 1:
                merged[key] = value
            else:
                raise ValueError("Inconsistent extracted feature banks")
        if len(set(merged["ids"])) != len(merged["ids"]):
            raise ValueError("Repeated original in distributed diagnostic extraction")
        result[primitive] = merged
    return result


def summarize_frozen_features(a, b, q, R, statistics, layer, cfg, physics):
    feature_report = dict(
        status="completed",
        config=cfg,
        source_hashes=source_hashes(),
        data=physics,
        layers={},
    )
    for g in P:
        row = summarize(b[g], layer, q, R[int(g)].cpu())
        row["content"] = content_check(a[g], b[g], layer, {"R": R[int(g)].cpu()})["R"]
        G = weighted_feature_gram(a[g]["aligned"][layer], a[g]["valid"])
        C = statistics[int(g)].finish()["c"].cpu()
        penalty = 1e-6 * G.diag().mean()
        T = torch.linalg.solve(G + penalty * torch.eye(len(G)), C.T).T.float()
        row["unconstrained_linear_diagnostic"] = summarize(b[g], layer, q, T)
        feature_report["layers"][g.name] = row
    return feature_report


def moments(pack, layer, device, rows=None):
    if pack["split"] != "train":
        raise ValueError("Never estimate R on DEV/TEST")
    rows = torch.arange(len(pack["ids"])) if rows is None else rows
    st = OperatorMoments(pack["source"][layer].shape[-1], device)
    for chunk in rows.split(32):
        st.add(
            pack["aligned"][layer][chunk].to(device),
            pack["target"][layer][chunk].to(device),
            pack["truth"][chunk].to(device),
            pack["valid"][chunk].to(device),
            pack["boxes"][chunk].to(device),
            [pack["ids"][i] for i in chunk.tolist()],
        )
    return st


def score(X, Y, valid, truth, boxes, coefficients, matrix):
    q = lambda x: x @ coefficients[:-1] + coefficients[-1]
    out = X @ matrix.T
    base = per_original_risk(X, Y, valid)
    risk = per_original_risk(out, Y, valid)
    rgb0 = per_original_rgb(q(X), truth, valid)
    rgb = per_original_rgb(q(out), truth, valid)
    result = dict(
        coordinate_feature_SSE=float(base.mean()),
        R_feature_SSE=float(risk.mean()),
        feature_gain_percent=percent_gain(float(base.mean()), float(risk.mean())),
        feature_gain_CI95=paired_interval(base - risk, 1000, 0.95, 505),
        coordinate_RGB_MSE=float(rgb0.mean()),
        R_RGB_MSE=float(rgb.mean()),
        observed_target_RGB_MSE=float(per_original_rgb(q(Y), truth, valid).mean()),
        RGB_gain_percent=percent_gain(float(rgb0.mean()), float(rgb.mean())),
        RGB_gain_CI95=paired_interval(rgb0 - rgb, 1000, 0.95, 506),
        coordinate_box_MSE=occupancy_mse(q(X), truth, valid, boxes),
        R_box_MSE=occupancy_mse(q(out), truth, valid, boxes),
        observed_target_box_MSE=occupancy_mse(q(Y), truth, valid, boxes),
        induced_RGB_prediction_change_MSE=float(
            per_original_rgb(q(out), q(X), valid).mean()
        ),
        orthogonal_norm_lower_bound=float(
            orthogonal_norm_lower_bound(X, Y, valid).mean()
        ),
    )
    annotated = boxes.bool()
    result["box_gain_CI95"] = None
    if int(annotated.sum()) >= 2:

        def box_risk(prediction):
            error = (prediction[annotated, :, 3] - truth[annotated, :, 3]).square()
            mask = valid[annotated]
            return (error * mask).sum(1) / mask.sum(1)

        result["box_gain_CI95"] = paired_interval(
            box_risk(q(X)) - box_risk(q(out)), 1000, 0.95, 507
        )
    return result


def summarize(pack, layer, coefficients, matrix):
    result = score(
        pack["aligned"][layer],
        pack["target"][layer],
        pack["valid"],
        pack["truth"],
        pack["boxes"],
        coefficients,
        matrix,
    )
    result["source_spectrum"] = carrier_channel_spectrum(
        pack["source"][layer], pack["source_valid"]
    )
    result["target_spectrum"] = carrier_channel_spectrum(
        pack["target"][layer], pack["valid"]
    )
    result["feature_error_over_target_variance"] = (
        result["R_feature_SSE"] / result["target_spectrum"]["trace"]
    )
    result["valid_patches_each"] = sorted(set(pack["valid"].sum(1).tolist()))
    return result


def closure(X, Y, valid, A, B, q, truth, boxes):
    """Measure data-weighted discrepancy between composition paths."""
    left, right = X @ A.T, X @ B.T
    variance = carrier_channel_spectrum(Y, valid)["trace"]
    read = lambda x: x @ q[:-1] + q[-1]
    risk = float(per_original_risk(left, right, valid).mean())
    return dict(
        data_feature_SSE=risk,
        discrepancy_over_target_spatial_variance=(
            risk / variance if variance > 0 else None
        ),
        target_spatial_variance=variance,
        left_RGB_MSE=float(per_original_rgb(read(left), truth, valid).mean()),
        right_RGB_MSE=float(per_original_rgb(read(right), truth, valid).mean()),
        imposed_in_training=False,
    )


@torch.no_grad()
def evaluate(model, head, R, weights, cfg, device, *, detailed=True):
    """Evaluate fixed relations and affine readouts on development originals."""
    layer = model.carrier_layer
    train, dev = ControlledImageNet(cfg, "train"), ControlledImageNet(cfg, "dev")
    ti = choose_indices(train, cfg["rigid_study"]["train_originals"], cfg["seed"] + 704)
    di = choose_indices(dev, cfg["rigid_study"]["dev_originals"], cfg["seed"] + 1709)
    a, b = extract(model, train, ti, device), extract(model, dev, di, device)
    source = a[P.ROT]
    q = readout(
        source["source"][layer],
        source["source_truth"],
        source["boxes"],
        cfg["evaluation"]["probe_ridge"],
    )
    tq = torch.cat((head.readout.weight.T, head.readout.bias[None]), 0).detach().cpu()
    matrices = R.detach().cpu()
    result = dict(
        primitives={},
        words={},
        unseen_mirror_starts={},
        compatibility={},
        eval_scope=dict(
            partition="dev",
            originals=len(di),
            train_probe_originals=len(ti),
            compositions_in_training=False,
            checkpoint_R_unchanged=True,
            test_used=False,
            action_predictor_learned=False,
            protocol_family="rotation-mirror-v1",
        ),
    )
    for g in P:
        pack = b[g]
        row = dict(
            fresh_TRAIN_q=summarize(pack, layer, q, matrices[int(g)]),
            training_q=summarize(pack, layer, tq, matrices[int(g)]),
        )
        row["content"] = content_check(a[g], b[g], layer, {"R": matrices[int(g)]})["R"]
        wrong = matrices[(int(g) + 1) % 4]
        row["wrong_R"] = score(
            pack["aligned"][layer],
            pack["target"][layer],
            pack["valid"],
            pack["truth"],
            pack["boxes"],
            tq,
            wrong,
        )
        result["primitives"][g.name] = row
    X0 = b[P.ROT]["source"][layer]
    word_values = {}
    for name, word in WORDS:
        targets, truths, grids, masks = [], [], [], []
        for start in range(0, len(di), cfg["train"]["micro_batch_size"]):
            queries = [
                word_world(dev, i, word)
                for i in di[start : start + cfg["train"]["micro_batch_size"]]
            ]
            targets.append(model(torch.cat([x[0] for x in queries]).to(device)).cpu())
            truths.append(torch.cat([x[1] for x in queries]))
            grids.append(torch.cat([x[2].grid for x in queries]))
            masks.append(torch.cat([x[2].valid for x in queries]))
        Y, truth = torch.cat(targets), torch.cat(truths)
        mapping = SamplingMap(torch.cat(grids), torch.cat(masks))
        X = warp(X0, mapping, model.patch_hw)
        matrix = compose_matrix(matrices, word)
        result["words"][name] = dict(
            fresh_TRAIN_q=score(
                X, Y, mapping.valid, truth, b[P.ROT]["boxes"], q, matrix
            ),
            training_q=score(X, Y, mapping.valid, truth, b[P.ROT]["boxes"], tq, matrix),
            numeric_slots=[int(g) for g in word],
            direct_original_render=True,
            direct_geometry_then_channel_product=True,
        )
        word_values[name] = (X, Y, mapping.valid, truth, matrix)
    identity = torch.eye(model.channels)
    for name in ("ROT_4", "MIRROR_2"):
        X, Y, v, t, matrix = word_values[name]
        result["compatibility"][name] = closure(
            X, Y, v, matrix, identity, tq, t, b[P.ROT]["boxes"]
        )
    X, Y, v, t, matrix = word_values["MIRROR_ROT_MIRROR"]
    result["compatibility"]["M_R_M_equals_R_inverse"] = closure(
        X,
        Y,
        v,
        matrix,
        compose_matrix(matrices, (P.ROT,) * 3),
        tq,
        t,
        b[P.ROT]["boxes"],
    )
    X, Y, v, t, matrix = word_values["MIRROR_BRIGHTNESS"]
    result["compatibility"]["M_B_equals_B_M"] = closure(
        X,
        Y,
        v,
        matrix,
        compose_matrix(matrices, (P.BRIGHTNESS, P.MIRROR)),
        tq,
        t,
        b[P.ROT]["boxes"],
    )
    for k in (1, 2, 3):
        pack = extract(
            model, dev, di, device, primitives=(P.MIRROR,), source_word=(P.ROT,) * k
        )[P.MIRROR]
        result["unseen_mirror_starts"][str(90 * k)] = dict(
            fresh_TRAIN_q=summarize(pack, layer, q, matrices[int(P.MIRROR)]),
            training_q=summarize(pack, layer, tq, matrices[int(P.MIRROR)]),
        )
    z, cls = [], []
    data = LeJEPAData(cfg, "dev")
    for start in range(0, len(di), cfg["train"]["micro_batch_size"]):
        pixels = torch.stack(
            [
                data.random_views(i)[0]
                for i in di[start : start + cfg["train"]["micro_batch_size"]]
            ]
        ).to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=cfg["train"]["bf16"] and device.type == "cuda",
        ):
            z.append(model.zero_embeddings(pixels).cpu())
            cls.append(model.cls_embeddings(pixels).cpu())
    z, cls = torch.cat(z), torch.cat(cls)
    v = torch.ones(len(z), 1, dtype=torch.bool)
    zero = zero_order_objective(cfg, torch.device("cpu"))
    _, terms = zero(z[None], 1, 20003)
    result["spectra"] = dict(
        projector=carrier_channel_spectrum(z[:, None], v),
        CLS=carrier_channel_spectrum(cls[:, None], v),
    )
    result["SIGReg_fixed_view"] = float(terms["nd0"])
    result["frozen_category"] = category_probe(model, train, dev, cfg, device)
    model.train()
    return result
