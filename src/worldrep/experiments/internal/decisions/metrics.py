"""Decision measurements and independent-original statistics."""

import hashlib

import torch


def tensor_digest(named):
    value = hashlib.sha256()
    for name, tensor in sorted(named, key=lambda row: row[0]):
        tensor = tensor.detach().cpu().contiguous()
        value.update(name.encode())
        value.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        value.update(tensor.numpy().tobytes())
    return value.hexdigest()


def paired_interval(values, seed=701, repetitions=1000):
    values = torch.as_tensor(values, dtype=torch.float64).flatten().cpu()
    if len(values) < 2 or not torch.isfinite(values).all() or repetitions < 10:
        raise ValueError("Need finite losses for at least two independent originals")
    generator = torch.Generator().manual_seed(seed)
    estimates = []
    for start in range(0, repetitions, 128):
        indices = torch.randint(
            len(values),
            (min(128, repetitions - start), len(values)),
            generator=generator,
        )
        estimates.append(values[indices].mean(1))
    low, high = torch.quantile(
        torch.cat(estimates), torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    return dict(
        mean=float(values.mean()),
        lower=float(low),
        upper=float(high),
        confidence=0.95,
        repetitions=repetitions,
        originals=len(values),
        bootstrap_unit="original",
    )


def select_indices(dataset, count, seed, balanced=True):
    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or not 2 <= count <= len(dataset.records)
    ):
        raise ValueError(
            "Requested DEV originals must be between two and the available count"
        )
    ordered = sorted(
        range(len(dataset.records)),
        key=lambda i: hashlib.sha256(
            (str(seed) + ":" + dataset.records[i]["id"]).encode()
        ).hexdigest(),
    )
    if not balanced:
        return ordered[:count]
    buckets = {}
    for i in ordered:
        buckets.setdefault(dataset.records[i]["label"], []).append(i)
    result = []
    depth = 0
    while len(result) < count:
        for label in sorted(buckets):
            if depth < len(buckets[label]):
                result.append(buckets[label][depth])
                if len(result) == count:
                    return result
        depth += 1
    return result
