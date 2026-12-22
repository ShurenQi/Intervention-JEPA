"""Training category probes and intervention-sequence evaluation."""

import torch
from worldrep.data.controlled.protocol import PredictionQuery
from worldrep.data.controlled.protocol import correspondence
from worldrep.data.controlled.protocol import render


def compose_matrix(relations, word):
    result = torch.eye(
        relations.shape[-1], device=relations.device, dtype=relations.dtype
    )
    for g in word:
        result = relations[int(g)] @ result
    return result


def word_world(dataset, index, word):
    """Render the final state and complete-path visible region from original pixels."""
    image, source, _, _, boxes = dataset.world(index)
    states = [source]
    for g in word:
        states.append(states[-1].intervene(g, dataset.protocol))
    target_image, outcome = render(image, states[-1], dataset.protocol, boxes)
    mapping = correspondence(
        source, states[-1], dataset.protocol.patch_hw, states[1:-1]
    )
    queries = []
    for previous, next_state, g in zip(states[:-1], states[1:], word):
        G, k, b = dataset.protocol.operator(g, source.c)
        desc = torch.cat((G.flatten(1), k, b), 1)
        queries.append(
            PredictionQuery(
                desc, correspondence(previous, next_state, dataset.protocol.patch_hw)
            )
        )
    available = (boxes[..., 2:] > boxes[..., :2]).all(-1).any(-1)
    backward = correspondence(
        states[-1], source, dataset.protocol.patch_hw, states[1:-1]
    )
    return target_image, outcome, mapping, queries, available, backward


def balanced_indices(dataset, per_class, seed):
    labels = sorted({r["label"] for r in dataset.records})
    generator = torch.Generator().manual_seed(seed)
    counts = {label: 0 for label in labels}
    selected = []
    for i in torch.randperm(len(dataset), generator=generator).tolist():
        label = dataset.records[i]["label"]
        if counts[label] < per_class:
            selected.append(i)
            counts[label] += 1
        if all(v == per_class for v in counts.values()):
            break
    if any(v != per_class for v in counts.values()):
        raise ValueError("Insufficient originals for the fixed balanced category probe")
    return selected


def fit_category(train_Z, labels, classes, ridge):
    """Fit a standardized affine ridge classifier on training originals."""
    X = train_Z.double()
    center, scale = X.mean(0), X.std(0).clamp_min(1e-6)
    X = (X - center) / scale
    X = torch.cat((X, torch.ones(len(X), 1, dtype=X.dtype)), 1)
    Y = torch.nn.functional.one_hot(labels.long(), classes).double()
    gram = X.T @ X / len(X)
    penalty = ridge * gram[:-1, :-1].diagonal().mean()
    regularizer = torch.eye(len(gram), dtype=X.dtype) * penalty
    regularizer[-1, -1] = 0
    coefficients = torch.linalg.solve(gram + regularizer, X.T @ Y / len(X))
    return center, scale, coefficients


def predict_category(Z, fitted):
    center, scale, coefficients = fitted
    X = (Z.double() - center) / scale
    X = torch.cat((X, torch.ones(len(X), 1, dtype=X.dtype)), 1)
    return (X @ coefficients).argmax(1)
