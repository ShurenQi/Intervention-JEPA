"""Process identities and deterministic model fingerprints."""

import hashlib
import json


def tensor_digest(named_tensors, identities=()):
    digest = hashlib.sha256("\n".join(identities).encode())
    for name, tensor in named_tensors:
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _world_digest(batch):
    values = [
        (name, getattr(batch, name))
        for name in ("o0", "oa", "og", "outcome0", "outcomeg", "g", "boxes_available")
    ]
    for name in ("action_query", "intervention_query"):
        query = getattr(batch, name)
        values.extend(
            [
                (name, query.condition),
                (name + ".grid", query.mapping.grid),
                (name + ".valid", query.mapping.valid),
            ]
        )
    values.extend(
        [
            ("pullback.grid", batch.pullback.grid),
            ("pullback.valid", batch.pullback.valid),
        ]
    )
    return tensor_digest(values, batch.image_ids)


def batch_digest(batch):
    """Hash each original independently of batch partitioning."""
    from worldrep.experiments.internal.representation.distributed import objects

    records = []
    for i, identity in enumerate(batch.world.image_ids):
        records.append(
            dict(
                id=identity,
                worlds=[_world_digest(w.select(slice(i, i + 1))) for w in batch.worlds],
                views=tensor_digest(
                    [(str(j), v[i : i + 1]) for j, v in enumerate(batch.views)],
                    (identity,),
                ),
            )
        )
    records = sum(objects(records), [])
    return dict(
        format="ordered-independent-originals-v1",
        originals=len(records),
        sha256=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
    )


def model_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
