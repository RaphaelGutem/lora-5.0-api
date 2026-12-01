import hashlib
import os
import psutil
from fastapi import APIRouter, Depends, HTTPException, Request, status
from app.api.schemas import (
    AndroidAssistenteRequest,
    AndroidAssistenteResponse,
    AndroidRascunhoDemanda,
    ChatRequest,
    ChatResponse,
    ComplaintCategory,
    EndSessionRequest,
    HealthResponse,
)
from app.config import Settings, get_settings
from app.nlp.orchestrator import ConversationOrchestrator
from app.observability.logger import get_logger
from app.session.manager import InMemorySessionManager

router = APIRouter()
logger = get_logger("lora.api")

MAPA_CATEGORIA_ANDROID = {
    ComplaintCategory.BURACOS_VIAS: "INFRAESTRUTURA",
    ComplaintCategory.CALCADAS_ACESSIBILIDADE: "INFRAESTRUTURA",
    ComplaintCategory.ILUMINACAO_PUBLICA: "ILUMINACAO_PUBLICA",
    ComplaintCategory.COLETA_LIXO: "MEIO_AMBIENTE",
    ComplaintCategory.ARVORES_AREAS_PUBLICAS: "MEIO_AMBIENTE",
    ComplaintCategory.SANEAMENTO_ESGOTO: "SANEAMENTO",
    ComplaintCategory.ALAGAMENTOS_DRENAGEM: "SANEAMENTO",
    ComplaintCategory.OUTROS: "OUTROS",
}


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


@router.post("/assistente", response_model=AndroidAssistenteResponse, tags=["Atendimento Android"])
async def assistente_android_endpoint(
    payload: AndroidAssistenteRequest,
    session_manager: InMemorySessionManager = Depends(get_session_manager),
    orchestrator: ConversationOrchestrator = Depends(get_orchestrator),
) -> AndroidAssistenteResponse:
    mensagens_usuario = [
        m.texto.strip()
        for m in payload.mensagens
        if m.papel.upper() == "USUARIO" and m.texto.strip()
    ]
    if not mensagens_usuario:
        return AndroidAssistenteResponse(
            mensagem="Olá! Sou a Lora. Me conte qual problema urbano você encontrou e onde ele está acontecendo."
        )

    chave_sessao = hashlib.sha256(mensagens_usuario[0].encode("utf-8")).hexdigest()[:24]
    session_id = f"android-{chave_sessao}"
    user_id = "android-cidadao"

    session = await session_manager.get_or_create(
        session_id=session_id,
        authenticated_user_id=user_id,
    )

    ultima_mensagem = mensagens_usuario[-1]
    chat_req = ChatRequest(
        session_id=session_id,
        authenticated_user_id=user_id,
        message=ultima_mensagem,
    )

    session.add_turn("user", ultima_mensagem)
    response = await orchestrator.process_turn(session, chat_req)
    session.add_turn("assistant", response.reply)

    rascunho_android = None
    if response.draft.category is not None:
        categoria_android = MAPA_CATEGORIA_ANDROID.get(response.draft.category, "OUTROS")
        descricao = response.draft.description or " ".join(mensagens_usuario)
        localizacao = response.draft.problem_location_text or ""
        if response.draft.reference_point:
            localizacao = f"{localizacao} (Ref.: {response.draft.reference_point})".strip()

        rascunho_android = AndroidRascunhoDemanda(
            titulo=f"{response.draft.category.value}"[:60],
            descricao=descricao,
            categoria=categoria_android,
            localizacao=localizacao,
        )

    logger.info(
        "Turno Android processado pela Lora 5.0",
        extra={
            "extra_data": {
                "stage": response.stage.value,
                "category": response.draft.category.value if response.draft.category else None,
                "confidence": response.draft.category_confidence,
            }
        },
    )

    return AndroidAssistenteResponse(
        mensagem=response.reply,
        rascunho=rascunho_android,
    )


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