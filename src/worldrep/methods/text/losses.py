"""Text adapter for the shared first-order objective."""

from functools import partial
from torch.nn import functional as F
from worldrep.methods.intervention import first_order_objective


def outcome_loss(logits, category, color, *, color_count=2):
    if isinstance(color_count, bool) or not isinstance(color_count, int) or color_count < 2:
        raise ValueError("Require at least two color outcomes")
    return 0.5 * (
        F.cross_entropy(logits[:, :-color_count], category)
        + F.cross_entropy(logits[:, -color_count:], color)
    )


def feature_mse(prediction, target):
    """Sentence feature risk averaged over samples and components."""
    return (prediction - target).square().mean()


def first_order_loss(head, relation, source, target, category, color, *,
                     color_count=2, target_color=None):
    """Return feature matching and category/color outcome anchoring.

    Rows are raw CLS states and the column-vector relation acts as source @ R.T.
    R is fixed during backpropagation; both encoded views retain their gradients."""
    if (
        source.ndim != 2
        or min(source.shape) < 1
        or target.shape != source.shape
        or relation.shape != (source.shape[-1], source.shape[-1])
    ):
        raise ValueError("Require matched [B,D] text states and a [D,D] relation")
    if target_color is None:
        if color_count != 2:
            raise ValueError("Declare target colors for a larger color vocabulary")
        target_color = 1 - color
    outcome_error = outcome_loss if color_count == 2 else partial(outcome_loss, color_count=color_count)
    return first_order_objective(
        source,
        target,
        relation,
        head,
        feature_error=feature_mse,
        outcome_error=outcome_error,
        source_outcome=(category, color),
        target_outcome=(category, target_color),
    )
