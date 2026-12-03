import re
import unicodedata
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

PROFANITY_OR_NONSENSE_PATTERN = re.compile(
    r"\b(pipi|popo|popó|coco|cocô|merda|bosta|porra|caralho|puta|fdp|vai se foder|cu|cú|pinto|rola|buceta|"
    r"xoxota|idiota|burro|otario|otário|palhaço|zoeira|teste|testando|asdf|qwerty|kkk+|haha+|rsrs+|"
    r"sei la|sei lá|nao sei|não sei|qualquer lugar|tanto faz|nenhum|nada)\b",
    re.IGNORECASE,
)

URBAN_PLACE_HINT = re.compile(
    r"\b(rua|r\.|avenida|av\.|travessa|tv\.|estrada|estr\.|pra[çc]a|largo|ladeira|alameda|rodovia|canal|"
    r"bairro|loteamento|conjunto|vila|quadra|bloco|km|n[ºo°]|numero|número|centro|orla|mercado|escola|"
    r"hospital|posto|igreja|terminal|esta[çc][aã]o|shopping|parque|ponte|viaduto|perto|pr[oó]ximo|"
    r"em frente|ao lado|esquina|defronte)\b",
    re.IGNORECASE,
)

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
    r"\b((?:há|ha|faz|desde)\s+(?:ontem|hoje|anteontem|semana passada|m[eê]s passado|\d+\s*(?:dias?|horas?|semanas?|meses?|anos?))|"
    r"ontem|hoje|anteontem|essa semana|esse m[eê]s|meses|semanas|dias)\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower().strip())
    no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    replacements = {
        r"\binfruestrutura\b": "infraestrutura",
        r"\binfra-estrutura\b": "infraestrutura",
        r"\binfra\s+estrutura\b": "infraestrutura",
        r"\bburraco\b": "buraco",
        r"\besgotu\b": "esgoto",
        r"\blixu\b": "lixo",
        r"\bpost[ei]\b": "poste",
        r"\balagamentu\b": "alagamento",
        r"\bvc\b": "voce",
        r"\bpq\b": "porque",
        r"\bqro\b": "quero",
    }
    cleaned = no_accents
    for pattern, repl in replacements.items():
        cleaned = re.sub(pattern, repl, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_abusive_or_nonsense(text: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < 2:
        return True
    if PROFANITY_OR_NONSENSE_PATTERN.search(cleaned):
        return True
    if re.search(r"(.)\1{4,}", cleaned.lower()):
        return True
    letters = re.findall(r"[a-zA-ZÀ-ÿ]", cleaned)
    if len(letters) >= 4 and not re.search(r"[aeiouáéíóúâêôãõAEIOUÁÉÍÓÚÂÊÔÃÕ]", cleaned):
        return True
    return False


def is_valid_location_input(text: str) -> bool:
    cleaned = text.strip()
    if is_abusive_or_nonsense(cleaned):
        return False
    if len(cleaned) < 5:
        return False
    if URBAN_PLACE_HINT.search(cleaned):
        return True
    words = [w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", cleaned) if len(w) >= 2]
    return len(words) >= 2 and any(re.search(r"[a-zA-ZÀ-ÿ]{3,}", w) for w in words)


def is_valid_reference_input(text: str) -> bool:
    cleaned = text.strip()
    if is_abusive_or_nonsense(cleaned):
        return False
    return len(cleaned) >= 3 and bool(re.search(r"[a-zA-ZÀ-ÿ0-9]{2,}", cleaned))


def is_valid_time_input(text: str) -> bool:
    cleaned = text.strip()
    if is_abusive_or_nonsense(cleaned):
        return False
    if TIME_PATTERN.search(cleaned):
        return True
    return bool(
        re.search(
            r"\b(\d+|um|uma|dois|duas|tr[eê]s|quatro|cinco|v[aá]rios|muito|pouco|dias?|semanas?|meses?|anos?|horas?|ontem|hoje)\b",
            cleaned,
            re.IGNORECASE,
        )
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
    lowered = normalize_text(text)
    mapping = {
        "buraco": ComplaintCategory.BURACOS_VIAS,
        "asfalto": ComplaintCategory.BURACOS_VIAS,
        "via": ComplaintCategory.BURACOS_VIAS,
        "rua": ComplaintCategory.BURACOS_VIAS,
        "infraestrutura": ComplaintCategory.BURACOS_VIAS,
        "ilumina": ComplaintCategory.ILUMINACAO_PUBLICA,
        "poste": ComplaintCategory.ILUMINACAO_PUBLICA,
        "lampada": ComplaintCategory.ILUMINACAO_PUBLICA,
        "escuro": ComplaintCategory.ILUMINACAO_PUBLICA,
        "lixo": ComplaintCategory.COLETA_LIXO,
        "entulho": ComplaintCategory.COLETA_LIXO,
        "limpeza": ComplaintCategory.COLETA_LIXO,
        "esgoto": ComplaintCategory.SANEAMENTO_ESGOTO,
        "saneamento": ComplaintCategory.SANEAMENTO_ESGOTO,
        "cano": ComplaintCategory.SANEAMENTO_ESGOTO,
        "vazamento": ComplaintCategory.SANEAMENTO_ESGOTO,
        "alagamento": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "alagada": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "drenagem": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "bueiro": ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        "calcada": ComplaintCategory.CALCADAS_ACESSIBILIDADE,
        "acessibilidade": ComplaintCategory.CALCADAS_ACESSIBILIDADE,
        "arvore": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "praca": ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        "outro": ComplaintCategory.OUTROS,
    }
    for keyword, cat in mapping.items():
        if keyword in lowered:
            return cat
    return None


def enrich_draft_from_message(draft: ComplaintDraft, message: str) -> ComplaintDraft:
    cleaned = message.strip()
    if is_abusive_or_nonsense(cleaned):
        return draft

    if not draft.problem_location_text:
        loc_match = LOCATION_PATTERN.search(cleaned)
        if loc_match and is_valid_location_input(loc_match.group(1)):
            draft.problem_location_text = loc_match.group(1).strip(" ,.")

    if not draft.reference_point:
        ref_match = REFERENCE_PATTERN.search(cleaned)
        if ref_match and is_valid_reference_input(ref_match.group(1)):
            draft.reference_point = ref_match.group(1).strip(" ,.")

    if not draft.occurrence_time:
        time_match = TIME_PATTERN.search(cleaned)
        if time_match:
            draft.occurrence_time = time_match.group(1).strip(" ,.")

    return draft