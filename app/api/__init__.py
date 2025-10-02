"""API package for FastAPI routers."""

from fastapi import APIRouter

from .routes import query, health, cost

# Central router that can be included in the FastAPI application.
api_router = APIRouter()
api_router.include_router(query.router, prefix="/query", tags=["query"])
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(cost.router, prefix="/cost", tags=["finops"])