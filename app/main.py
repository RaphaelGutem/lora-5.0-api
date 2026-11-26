from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.routes import router
from app.backend_client.client import HttpBackendClient
from app.backend_client.mock_client import MockBackendClient
from app.config import get_settings
from app.llm.responder import HybridResponsePolisher
from app.nlp.classifier import UrbanComplaintClassifier
from app.nlp.orchestrator import ConversationOrchestrator
from app.observability.logger import get_logger
from app.session.manager import InMemorySessionManager

logger = get_logger("lora.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.session_manager = InMemorySessionManager(
        ttl_seconds=settings.session_ttl_seconds,
        max_sessions=settings.max_active_sessions,
    )
    if settings.use_mock_backend:
        backend_client = MockBackendClient()
    else:
        backend_client = HttpBackendClient(
            base_url=settings.main_backend_url,
            timeout=settings.main_backend_timeout,
        )
    app.state.backend_client = backend_client

    classifier = UrbanComplaintClassifier()
    responder = HybridResponsePolisher(settings=settings)
    app.state.orchestrator = ConversationOrchestrator(
        classifier=classifier,
        backend_client=backend_client,
        responder=responder,
    )
    logger.info(
        "Serviço Lora 5.0 inicializado",
        extra={
            "extra_data": {
                "backend_mode": "mock" if settings.use_mock_backend else "remote",
                "llm_provider": settings.llm_provider,
                "high_threshold": classifier.high_threshold,
                "intermediate_threshold": classifier.intermediate_threshold,
            }
        },
    )
    yield
    logger.info("Serviço Lora 5.0 encerrado")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="API REST da assistente virtual híbrida Lora 5.0 para denúncias urbanas.",
        lifespan=lifespan,
    )
    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
