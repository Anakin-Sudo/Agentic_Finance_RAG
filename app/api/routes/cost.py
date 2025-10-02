"""Cost metrics endpoint.

This module exposes an endpoint that returns accumulated token counts
and cost estimates for embeddings and completions. Clients can use
this information to monitor FinOps budget consumption. The cost
metrics are computed via the ``utils.cost_tracker`` module and are
reset only when the application restarts or when explicitly reset.
"""

from __future__ import annotations

from fastapi import APIRouter

from utils.cost_tracker import get_cost_metrics

router = APIRouter()


@router.get("/", summary="Retrieve cost metrics", tags=["finops"])
async def get_cost() -> dict:
    """Return current token usage and estimated costs.

    The response includes the number of embedding and completion
    tokens consumed as well as estimated cost in USD for each
    category and the total cost. Costs are computed using the
    pricing defined in the configuration (``costs`` section).

    Returns
    -------
    dict
        Dictionary with keys ``embedding_tokens``,
        ``completion_tokens``, ``embedding_cost_usd``,
        ``completion_cost_usd`` and ``total_cost_usd``.
    """
    return get_cost_metrics()