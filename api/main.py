"""FastAPI application entrypoint for the Intelligent Fraud Detection System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.database import init_db
from api.monitoring import SimpleRateLimiter, build_monitor_singleton
from api.predictor import FraudPredictorService
from api.routes.health import router as health_router
from api.routes.monitoring import router as monitoring_router
from api.routes.predictions import router as predictions_router
from src.config import get_settings

logger = logging.getLogger(__name__)


def create_app(
    predictor_service: FraudPredictorService | None = None,
    database_url: str | None = None,
) -> FastAPI:
    """Factory creating a configured FastAPI application instance."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(database_url or settings.database_url)
        predictor = predictor_service or FraudPredictorService()
        if predictor_service is None:
            predictor.load()
        app.state.predictor = predictor
        app.state.monitor = build_monitor_singleton()
        app.state.rate_limiter = SimpleRateLimiter(settings.rate_limit_requests_per_min)
        yield

    app = FastAPI(
        title="Intelligent Fraud Detection API",
        description=(
            "Production-style financial transaction fraud scoring API backed by a "
            "versioned ML pipeline, SHAP explanations, SQLAlchemy persistence, and "
            "input drift monitoring. Advisory review tool only — never auto-blocks funds."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Pre-initialize state for direct inspection before lifespan runs if needed
    app.state.predictor = predictor_service or FraudPredictorService()
    app.state.monitor = build_monitor_singleton()
    app.state.rate_limiter = SimpleRateLimiter(settings.rate_limit_requests_per_min)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        if request.url.path.startswith("/predict"):
            client_ip = request.client.host if request.client else "unknown"
            if not request.app.state.rate_limiter.allow(client_ip):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        request.app.state.monitor.record_validation_failure()
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": "Input validation failed.", "errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request.app.state.monitor.record_error()
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    app.include_router(health_router)
    app.include_router(predictions_router)
    app.include_router(monitoring_router)

    @app.get("/", tags=["System & Model Metadata"])
    def root() -> dict[str, str]:
        return {
            "service": "Intelligent Fraud Detection API",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
