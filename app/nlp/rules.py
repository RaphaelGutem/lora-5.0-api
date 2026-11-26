import re
from typing import Optional
from app.api.schemas import ComplaintCategory, ComplaintDraft, PriorityLevel


URGENT_KEYWORDS = re.compile(
    r"\b(alta tens[aã]o|fio ca[ií]do|choque|desabamento|deslizamento|cratera|queda de [aá]rvore|"
    r"árvore caiu|arvore caiu|bloqueou a passagem|risco de morte|acidente|esgoto.*c[eé]u aberto|"
    r"esgoto estourado|moradores ilhados|muro.*cedendo)\b",
    re.IGNORECASE,
)

HIGH_KEYWORDS = re.compile(
    r"\b(esgoto|vazamento|bueiro entupido|sem[aá]foro apagado|sem corrim[aã]o|escola|posto de sa[uú]de|"
    r"idoso|cadeirante|cachorro morto|ratos|baratas|breu|totalmente escuro|alagada|alagamento)\b",
    re.IGNORECASE,
)


def calculate_priority(category: Optional[ComplaintCategory], text: str) -> PriorityLevel:
    if URGENT_KEYWORDS.search(text):
        return PriorityLevel.URGENTE
    if HIGH_KEYWORDS.search(text):
        return PriorityLevel.ALTA

    if category in (
        ComplaintCategory.SANEAMENTO_ESGOTO,
        ComplaintCategory.ALAGAMENTOS_DRENAGEM,
        ComplaintCategory.ILUMINACAO_PUBLICA,
    ):
        return PriorityLevel.ALTA

    if category in (
        ComplaintCategory.BURACOS_VIAS,
        ComplaintCategory.ARVORES_AREAS_PUBLICAS,
        ComplaintCategory.CALCADAS_ACESSIBILIDADE,
    ):
        return PriorityLevel.MEDIA

    return PriorityLevel.BAIXA


def get_next_missing_field_question(draft: ComplaintDraft) -> Optional[str]:
    if not draft.problem_location_text and not draft.location_confirmed:
        return (
            "Qual é o endereço aproximado (rua, avenida ou bairro) onde o problema está acontecendo? "
            "Se preferir, você também pode confirmar o uso da localização atual do seu aparelho."
        )

    if not draft.reference_point:
        return "Você poderia informar um ponto de referência próximo ao local (ex.: número, praça, escola ou comércio)?"

    if not draft.occurrence_time:
        return "Há quanto tempo aproximadamente esse problema está ocorrendo?"

    return None
