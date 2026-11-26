from typing import Optional
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConfidenceLevel,
    ConversationStage,
)
from app.backend_client.client import BaseBackendClient
from app.llm.responder import HybridResponsePolisher
from app.nlp.classifier import UrbanComplaintClassifier
from app.nlp.extractor import (
    enrich_draft_from_message,
    extract_category_from_text,
    extract_protocol_code,
    is_affirmative,
    is_negative,
    is_tracking_intent,
)
from app.nlp.rules import calculate_priority, get_next_missing_field_question
from app.session.state import SessionState


class ConversationOrchestrator:
    def __init__(
        self,
        classifier: UrbanComplaintClassifier,
        backend_client: BaseBackendClient,
        responder: Optional[HybridResponsePolisher] = None,
    ) -> None:
        self.classifier = classifier
        self.backend_client = backend_client
        self.responder = responder

    async def process_turn(self, session: SessionState, payload: ChatRequest) -> ChatResponse:
        msg = payload.message.strip()
        protocol_number: Optional[str] = None

        if is_tracking_intent(msg) or session.stage == ConversationStage.TRACKING:
            return await self._handle_tracking(session, msg)

        if session.stage == ConversationStage.GREETING:
            session.stage = ConversationStage.CLASSIFYING
            reply = (
                "Olá! Eu sou a Lora, assistente virtual baseada em inteligência artificial "
                "para registro e acompanhamento de denúncias urbanas. "
                "As classificações e prioridades sugeridas aqui são automatizadas para agilizar "
                "o atendimento. Descreva o problema urbano que você deseja relatar ou informe um "
                "protocolo para acompanhar."
            )
            return await self._build_response(session, reply)

        if session.stage == ConversationStage.CLASSIFYING:
            category, confidence, level = self.classifier.predict(msg)
            session.draft.category = category
            session.draft.category_confidence = confidence
            session.draft.confidence_level = level
            session.draft.description = msg
            session.draft.suggested_priority = calculate_priority(category, msg)
            enrich_draft_from_message(session.draft, msg)

            if level == ConfidenceLevel.ALTA:
                if not get_next_missing_field_question(session.draft):
                    return await self._prepare_confirmation_summary(
                        session,
                        prefix=(
                            f"Entendi! Classifiquei seu relato em **{category.value}** "
                            f"(prioridade sugerida: **{session.draft.suggested_priority.value}**).\n"
                        ),
                    )
                session.stage = ConversationStage.COLLECTING_DETAILS
                reply = (
                    f"Entendi! Classifiquei seu relato em **{category.value}** "
                    f"(prioridade sugerida: **{session.draft.suggested_priority.value}**). "
                    f"{self._next_step_prompt(session, payload)}"
                )
            elif level == ConfidenceLevel.INTERMEDIARIA:
                session.stage = ConversationStage.CONFIRMING_CATEGORY
                reply = (
                    f"Pelo seu relato, o problema parece estar relacionado a **{category.value}**. "
                    "Você confirma essa categoria? (Responda *sim* ou informe a categoria correta)."
                )
            else:
                session.clarification_attempts += 1
                if session.clarification_attempts >= 2:
                    session.stage = ConversationStage.HUMAN_ESCALATION
                    session.draft.requires_human_review = True
                    reply = (
                        "Ainda não consegui identificar com segurança o tipo de problema urbano. "
                        "Vou encaminhar seu atendimento para triagem humana especializada para garantir "
                        "que sua demanda seja tratada corretamente."
                    )
                else:
                    reply = (
                        "Não consegui identificar claramente qual é o problema urbano. "
                        "Você poderia descrever com mais detalhes o que está acontecendo "
                        "(por exemplo: buraco na rua, poste apagado, lixo acumulado, esgoto, alagamento, calçada ou árvore)?"
                    )
            return await self._build_response(session, reply)

        if session.stage == ConversationStage.CONFIRMING_CATEGORY:
            if is_affirmative(msg):
                if not get_next_missing_field_question(session.draft):
                    return await self._prepare_confirmation_summary(
                        session,
                        prefix=f"Perfeito, categoria **{session.draft.category.value}** confirmada.\n",
                    )
                session.stage = ConversationStage.COLLECTING_DETAILS
                reply = (
                    f"Perfeito, categoria **{session.draft.category.value}** confirmada. "
                    f"{self._next_step_prompt(session, payload)}"
                )
            else:
                manual_cat = extract_category_from_text(msg)
                if manual_cat:
                    session.draft.category = manual_cat
                    session.draft.suggested_priority = calculate_priority(
                        manual_cat, session.draft.description or msg
                    )
                    if not get_next_missing_field_question(session.draft):
                        return await self._prepare_confirmation_summary(
                            session,
                            prefix=f"Categoria ajustada para **{manual_cat.value}**.\n",
                        )
                    session.stage = ConversationStage.COLLECTING_DETAILS
                    reply = (
                        f"Categoria ajustada para **{manual_cat.value}**. "
                        f"{self._next_step_prompt(session, payload)}"
                    )
                else:
                    session.clarification_attempts += 1
                    if session.clarification_attempts >= 2:
                        session.stage = ConversationStage.HUMAN_ESCALATION
                        session.draft.requires_human_review = True
                        reply = (
                            "Como não foi possível definir a categoria automaticamente, "
                            "encaminhei seu relato para análise de um atendente humano."
                        )
                    else:
                        reply = (
                            "Certo! Qual destas categorias melhor representa o problema: "
                            "Buracos nas vias, Iluminação pública, Coleta de lixo, Saneamento/esgoto, "
                            "Alagamentos/drenagem, Calçadas/acessibilidade, Árvores/praças ou Outros?"
                        )
            return await self._build_response(session, reply)

        if session.stage == ConversationStage.COLLECTING_DETAILS:
            if (
                not session.draft.problem_location_text
                and not session.draft.location_confirmed
                and payload.user_gps is not None
                and is_affirmative(msg)
            ):
                session.draft.problem_gps = payload.user_gps
                session.draft.location_confirmed = True
                session.draft.problem_location_text = (
                    f"Coordenadas GPS ({payload.user_gps.latitude:.5f}, {payload.user_gps.longitude:.5f})"
                )
            else:
                prev_loc = session.draft.problem_location_text
                prev_ref = session.draft.reference_point
                prev_time = session.draft.occurrence_time
                enrich_draft_from_message(session.draft, msg)

                if not prev_loc and not session.draft.problem_location_text and not session.draft.location_confirmed:
                    session.draft.problem_location_text = msg
                elif prev_loc and not prev_ref and not session.draft.reference_point:
                    session.draft.reference_point = msg
                elif prev_loc and prev_ref and not prev_time and not session.draft.occurrence_time:
                    session.draft.occurrence_time = msg

            next_q = get_next_missing_field_question(session.draft)
            if next_q:
                return await self._build_response(session, self._next_step_prompt(session, payload))

            return await self._prepare_confirmation_summary(session)

        if session.stage == ConversationStage.CONFIRMING_REPORT:
            if is_affirmative(msg):
                created = await self.backend_client.create_complaint(
                    authenticated_user_id=session.authenticated_user_id,
                    draft=session.draft,
                )
                protocol_number = created.get("protocol_number")
                session.stage = ConversationStage.CLOSED
                reply = (
                    f"✅ Denúncia registrada com sucesso! Seu número de protocolo é **{protocol_number}**.\n"
                    "Você pode consultar o andamento a qualquer momento informando esse protocolo."
                )
            elif is_negative(msg):
                session.stage = ConversationStage.CLOSED
                reply = "Registro cancelado conforme solicitado. Se precisar relatar outro problema, estou à disposição."
            else:
                reply = "Por favor, responda **sim** para confirmar o envio da denúncia ou **não** para cancelar."
            return await self._build_response(session, reply, protocol_number=protocol_number)

        if session.stage == ConversationStage.HUMAN_ESCALATION:
            reply = (
                "Seu atendimento já está marcado para revisão humana. "
                "Um analista verificará sua mensagem em breve."
            )
            return await self._build_response(session, reply)

        reply = "Este atendimento já foi encerrado. Inicie uma nova sessão ou informe um protocolo para consulta."
        return await self._build_response(session, reply)

    async def _prepare_confirmation_summary(
        self, session: SessionState, prefix: str = ""
    ) -> ChatResponse:
        duplicates = await self.backend_client.find_potential_duplicates(
            category=session.draft.category.value,
            location_text=session.draft.problem_location_text or "",
        )
        dup_notice = ""
        if duplicates:
            first_dup = duplicates[0]
            dup_notice = (
                f"\n⚠️ **Aviso:** Já existe uma ocorrência semelhante registrada neste local "
                f"(Protocolo **{first_dup['protocol_number']}** - Status: *{first_dup['status']}*). "
                "Mesmo assim, deseja confirmar o envio de um novo registro?\n"
            )

        session.stage = ConversationStage.CONFIRMING_REPORT
        reply = (
            f"{prefix}{dup_notice}"
            "Confira o resumo da sua denúncia antes do envio:\n"
            f"• **Categoria:** {session.draft.category.value}\n"
            f"• **Prioridade sugerida (IA):** {session.draft.suggested_priority.value}\n"
            f"• **Local:** {session.draft.problem_location_text}\n"
            f"• **Referência:** {session.draft.reference_point}\n"
            f"• **Tempo de ocorrência:** {session.draft.occurrence_time}\n"
            f"• **Descrição:** {session.draft.description}\n\n"
            "Posso confirmar e registrar esta denúncia agora? (Responda *sim* ou *não*)."
        )
        return await self._build_response(session, reply)

    def _next_step_prompt(self, session: SessionState, payload: ChatRequest) -> str:
        if not session.draft.problem_location_text and not session.draft.location_confirmed:
            if payload.user_gps is not None:
                return (
                    "Detectei a localização aproximada do seu aparelho. "
                    "Você confirma que o problema está no local onde você se encontra agora, "
                    "ou prefere digitar o endereço (rua e bairro)?"
                )
        q = get_next_missing_field_question(session.draft)
        return q or ""

    async def _handle_tracking(self, session: SessionState, msg: str) -> ChatResponse:
        session.stage = ConversationStage.TRACKING
        complaints = await self.backend_client.get_user_complaints(session.authenticated_user_id)
        code = extract_protocol_code(msg)

        if not complaints:
            reply = "Não encontrei denúncias registradas para o seu usuário até o momento."
            return await self._build_response(session, reply)

        if code:
            matched = [c for c in complaints if c.get("protocol_number", "").upper() == code]
            if matched:
                rec = matched[0]
                reply = (
                    f"📋 **Protocolo {rec['protocol_number']}**\n"
                    f"• **Categoria:** {rec['category']}\n"
                    f"• **Local:** {rec['problem_location_text']}\n"
                    f"• **Status atual:** {rec['status']}"
                )
            else:
                reply = f"Não localizei o protocolo **{code}** vinculado à sua conta."
            return await self._build_response(session, reply, protocol_number=code)

        lines = [
            f"• **{c['protocol_number']}** — {c['category']} (*{c['status']}*)"
            for c in complaints
        ]
        reply = "Aqui estão suas denúncias registradas:\n" + "\n".join(lines)
        return await self._build_response(session, reply)

    async def _build_response(
        self,
        session: SessionState,
        reply: str,
        protocol_number: Optional[str] = None,
    ) -> ChatResponse:
        fallback_active = True
        final_reply = reply
        if self.responder is not None:
            final_reply, fallback_active = await self.responder.polish(session, reply)

        return ChatResponse(
            session_id=session.session_id,
            stage=session.stage,
            reply=final_reply,
            draft=session.draft,
            protocol_number=protocol_number,
            is_automated_notice=True,
            fallback_active=fallback_active,
        )
