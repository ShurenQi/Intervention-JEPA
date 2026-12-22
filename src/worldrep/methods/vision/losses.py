"""Spatial adapter for the shared first-order objective."""

from functools import partial
from worldrep.data.controlled.protocol import warp
from worldrep.methods.vision.objectives import patch_sse, outcome_sse
from worldrep.methods.intervention import first_order_objective


def first_order_terms(model, head, relations, batch):
    """Match intervened patch states and predict source and endpoint outcomes.

    Channel transport is followed by geometric resampling onto the endpoint
    grid. The outcome head reads linear RGB and object-box occupancy."""
    U0, Ug = model(batch.o0), model(batch.og)
    fit1, nd1 = first_order_objective(
        U0,
        Ug,
        relations,
        head,
        primitive_ids=batch.g,
        spatial=partial(
            warp, mapping=batch.intervention_query.mapping, source_hw=model.patch_hw
        ),
        fp32=True,
        feature_error=patch_sse,
        feature_args=(batch.intervention_query.mapping.valid,),
        outcome_error=outcome_sse,
        source_outcome=(batch.outcome0, batch.pullback.valid, batch.boxes_available),
        target_outcome=(
            batch.outcomeg,
            batch.intervention_query.mapping.valid,
            batch.boxes_available,
        ),
        joint_readout=True,
    )
    return dict(fit1=fit1, nd1=nd1)
