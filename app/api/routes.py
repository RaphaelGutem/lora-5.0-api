import os
import psutil
from fastapi import APIRouter, Depends, HTTPException, Request, status
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    EndSessionRequest,
    HealthResponse,
)
from app.config import Settings, get_settings
from app.nlp.orchestrator import ConversationOrchestrator
from app.observability.logger import get_logger
from app.session.manager import InMemorySessionManager

router = APIRouter()
logger = get_logger("lora.api")


def get_session_manager(request: Request) -> InMemorySessionManager:
    return request.app.state.session_manager


def get_orchestrator(request: Request) -> ConversationOrchestrator:
    return request.app.state.orchestrator


@router.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
async def health_check(
    settings: Settings = Depends(get_settings),
    session_manager: InMemorySessionManager = Depends(get_session_manager),
) -> HealthResponse:
    process = psutil.Process(os.getpid())
    memory_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        active_sessions=await session_manager.active_count(),
        memory_mb=memory_mb,
        backend_mode="mock" if settings.use_mock_backend else "remote",
    )


@router.post("/chat", response_model=ChatResponse, tags=["Atendimento"])
async def chat_endpoint(
    payload: ChatRequest,
    session_manager: InMemorySessionManager = Depends(get_session_manager),
    orchestrator: ConversationOrchestrator = Depends(get_orchestrator),
) -> ChatResponse:
    try:
        session = await session_manager.get_or_create(
            session_id=payload.session_id,
            authenticated_user_id=payload.authenticated_user_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    session.add_turn("user", payload.message)
    response = await orchestrator.process_turn(session, payload)
    session.add_turn("assistant", response.reply)

    logger.info(
        "Turno processado pelo motor híbrido",
        extra={
            "extra_data": {
                "stage": response.stage.value,
                "category": response.draft.category.value if response.draft.category else None,
                "confidence": response.draft.category_confidence,
            }
        },
    )
    return response


@router.post("/session/end", tags=["Atendimento"])
async def end_session(
    payload: EndSessionRequest,
    session_manager: InMemorySessionManager = Depends(get_session_manager),
) -> dict:
    try:
        removed = await session_manager.delete(
            session_id=payload.session_id,
            authenticated_user_id=payload.authenticated_user_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    return {"closed": removed}
