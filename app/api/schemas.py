from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ComplaintCategory(str, Enum):
    BURACOS_VIAS = "Buracos e danos nas vias"
    ILUMINACAO_PUBLICA = "Iluminação pública"
    COLETA_LIXO = "Coleta de lixo e limpeza urbana"
    SANEAMENTO_ESGOTO = "Saneamento e esgoto"
    ALAGAMENTOS_DRENAGEM = "Alagamentos e drenagem"
    CALCADAS_ACESSIBILIDADE = "Calçadas e acessibilidade"
    ARVORES_AREAS_PUBLICAS = "Árvores e áreas públicas"
    OUTROS = "Outros problemas urbanos"


class PriorityLevel(str, Enum):
    BAIXA = "Baixa"
    MEDIA = "Média"
    ALTA = "Alta"
    URGENTE = "Urgente"


class ConfidenceLevel(str, Enum):
    ALTA = "Alta"
    INTERMEDIARIA = "Intermediária"
    BAIXA = "Baixa"


class ConversationStage(str, Enum):
    GREETING = "GREETING"
    CLASSIFYING = "CLASSIFYING"
    CONFIRMING_CATEGORY = "CONFIRMING_CATEGORY"
    COLLECTING_DETAILS = "COLLECTING_DETAILS"
    CHECKING_DUPLICATES = "CHECKING_DUPLICATES"
    CONFIRMING_REPORT = "CONFIRMING_REPORT"
    HUMAN_ESCALATION = "HUMAN_ESCALATION"
    TRACKING = "TRACKING"
    CLOSED = "CLOSED"


class GPSLocation(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    accuracy_meters: Optional[float] = Field(default=None, ge=0.0)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=100)
    authenticated_user_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    user_gps: Optional[GPSLocation] = None


class ComplaintDraft(BaseModel):
    category: Optional[ComplaintCategory] = None
    category_confidence: Optional[float] = None
    confidence_level: Optional[ConfidenceLevel] = None
    description: Optional[str] = None
    problem_location_text: Optional[str] = None
    problem_gps: Optional[GPSLocation] = None
    location_confirmed: bool = False
    reference_point: Optional[str] = None
    occurrence_time: Optional[str] = None
    additional_info: Optional[str] = None
    suggested_priority: Optional[PriorityLevel] = None
    requires_human_review: bool = False


class ChatResponse(BaseModel):
    session_id: str
    stage: ConversationStage
    reply: str
    draft: ComplaintDraft
    protocol_number: Optional[str] = None
    is_automated_notice: bool = True
    fallback_active: bool = False


class EndSessionRequest(BaseModel):
    session_id: str
    authenticated_user_id: str


class HealthResponse(BaseModel):
    status: str
    version: str
    active_sessions: int
    memory_mb: float
    backend_mode: str

class AndroidMensagem(BaseModel):
    papel: str
    texto: str


class AndroidAssistenteRequest(BaseModel):
    mensagens: list[AndroidMensagem]


class AndroidRascunhoDemanda(BaseModel):
    titulo: str
    descricao: str
    categoria: str
    localizacao: str = ""


class AndroidAssistenteResponse(BaseModel):
    mensagem: str
    rascunho: Optional[AndroidRascunhoDemanda] = None