import re
from typing import Optional
from app.api.schemas import ComplaintCategory, ComplaintDraft


AFFIRMATIVE_PATTERNS = re.compile(
    r"^(sim|s|claro|com certeza|isso|exato|correto|pode|confirmo|ok|beleza|tá|ta|pode mandar|pode registrar)\b",
    re.IGNORECASE,
)
NEGATIVE_PATTERNS = re.compile(
    r"^(não|nao|n|negativo|errado|outra|outro|cancelar|cancela)\b",
    re.IGNORECASE,
)
TRACKING_PATTERNS = re.compile(
    r"\b(acompanhar|status|andamento|protocolo|minhas den[uú]ncias|urb-\d{4}-[a-z0-9]+)\b",
    re.IGNORECASE,
)
PROTOCOL_CODE_PATTERN = re.compile(r"\b(URB-\d{4}-[A-Z0-9]{4})\b", re.IGNORECASE)

LOCATION_PATTERN = re.compile(
    r"\b(?:na|no|em|da|do|pela|pelo)?\s*"
    r"((?:rua|r\.|avenida|av\.|travessa|tv\.|estrada|estr\.|praça|praca|largo|ladeira|alameda|rodovia|canal|bairro)\s+"
    r"[a-zA-ZÀ-ÿ0-9\s\-\.]{3,60}?)"
    r"(?=(?:,|\.|;|\s+(?:perto|pr[oó]ximo|em frente|ao lado|esquina|há|ha|faz|desde|com|que|está|esta|tá|ta)\b|$))",
    re.IGNORECASE,
)

REFERENCE_PATTERN = re.compile(
    r"\b((?:perto|pr[oó]ximo|em frente|ao lado|na esquina|defronte)\s+(?:a|ao|à|da|do|de)?\s*[a-zA-ZÀ-ÿ0-9\s\-\.]{3,50})",
    re.IGNORECASE,
)

TIME_PATTERN = re.compile(
    r"\b((?:há|ha|faz|desde)\s+(?:ontem|hoje|anteontem|semana passada|m[eê]s passado|\d+\s*(?:dias?|horas?|semanas?|meses?))|"
    r"ontem|hoje|essa semana|esse m[eê]s)\b",
    re.IGNORECASE,
)


def is_affirmative(text: str) -> bool:
    return bool(AFFIRMATIVE_PATTERNS.search(text.strip()))


def is_negative(text: str) -> bool:
    return bool(NEGATIVE_PATTERNS.search(text.strip()))


def is_tracking_intent(text: str) -> bool:
    return bool(TRACKING_PATTERNS.search(text.strip()))


def extract_protocol_code(text: str) -> Optional[str]:
    match = PROTOCOL_CODE_PATTERN.search(text)
    return match.group(1).upper() if match else None


def extract_category_from_text(text: str) -> Optional[ComplaintCategory]:
    lowered = text.lower()
    mapping = {
        "buraco": ComplaintCategory.BURACOS_VIAS,
        "asfalto": ComplaintCategory.BURACOS_VIAS,
        "via": ComplaintCategory.BURACOS_VIAS,
        "ilumina": ComplaintCategory.ILUMINACAO_PUBLICA,
        "poste": ComplaintCategory.ILUMINACAO_PUBLICA,
        "lâmpada": ComplaintCategory.ILUMINACAO_PUBLICA,
        "lampada": ComplaintCategory.ILUMINACAO_PUBLICA,
        "lixo": ComplaintCategory.COLETA_LIXO,
        "entulho": ComplaintCategory.COLETA_LIXO,
        "limpeza": ComplaintCategory.COLETA_LIXO,
        "esgoto": ComplaintCategory.SANEAMENTO_ESGOTO,
        "saneamento": ComplaintCategory.SANEAMENTO_ESGOTO,
        "alagamento": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "drenagem": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "bueiro": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "calçada": ComplaintCategory.CALCADAS_ACESSIBILIDADE,
        "calcada": ComplaintCategory.CALCADAS_ACESSIBILIDADE,
        "acessibilidade": ComplaintCategory.CALCADAS_ACESSIBILIDADE,
        "árvore": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "arvore": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "praça": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "praca": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "outro": ComplaintCategory.OUTROS,
    }
    for keyword, cat in mapping.items():
        if keyword in lowered:
            return cat
    return None


def enrich_draft_from_message(draft: ComplaintDraft, message: str) -> ComplaintDraft:
    cleaned = message.strip()

    if not draft.problem_location_text:
        loc_match = LOCATION_PATTERN.search(cleaned)
        if loc_match:
            draft.problem_location_text = loc_match.group(1).strip(" ,.")

    if not draft.reference_point:
        ref_match = REFERENCE_PATTERN.search(cleaned)
        if ref_match:
            draft.reference_point = ref_match.group(1).strip(" ,.")

    if not draft.occurrence_time:
        time_match = TIME_PATTERN.search(cleaned)
        if time_match:
            draft.occurrence_time = time_match.group(1).strip(" ,.")

    return draft
