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
    is_abusive_or_nonsense,
    is_affirmative,
    is_negative,
    is_tracking_intent,
    is_valid_location_input,
    is_valid_reference_input,
    is_valid_time_input,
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
                "Olá! Eu sou a Lora, sua assistente para registrar problemas na cidade. "
                "Me conta o que está acontecendo na sua rua ou bairro (ou informe um protocolo para acompanhar)."
            )
            return await self._build_response(session, reply)

        if session.stage == ConversationStage.CLASSIFYING:
            if is_abusive_or_nonsense(msg):
                session.clarification_attempts += 1
                if session.clarification_attempts >= 2:
                    session.stage = ConversationStage.CLOSED
                    return await self._build_response(
                        session,
                        "Não consegui registrar uma solicitação válida. Quando precisar relatar um problema real na cidade, é só chamar!",
                    )
                return await self._build_response(
                    session,
                    "Não entendi o problema. Por favor, descreva com seriedade o que está acontecendo na rua ou no bairro (ex.: buraco no asfalto, poste apagado, lixo acumulado).",
                )

            category, confidence, level = self.classifier.predict(msg)
            keyword_cat = extract_category_from_text(msg)
            if level == ConfidenceLevel.BAIXA and keyword_cat is not None:
                category = keyword_cat
                level = ConfidenceLevel.INTERMEDIARIA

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
                        prefix="Perfeito, já entendi o problema.\n",
                    )
                session.stage = ConversationStage.COLLECTING_DETAILS
                reply = f"Entendi! Vou te ajudar a registrar isso. {self._next_step_prompt(session, payload)}"
            elif level == ConfidenceLevel.INTERMEDIARIA:
                session.stage = ConversationStage.CONFIRMING_CATEGORY
                reply = (
                    f"Pelo que você descreveu, o problema é sobre **{category.value.lower()}**, certo? "
                    "(Responda *sim* ou me explique melhor o que está acontecendo)."
                )
            else:
                session.clarification_attempts += 1
                if session.clarification_attempts >= 2:
                    session.stage = ConversationStage.HUMAN_ESCALATION
                    session.draft.requires_human_review = True
                    reply = (
                        "Ainda não consegui entender exatamente qual é o problema. "
                        "Vou encaminhar seu relato para nossa equipe analisar com cuidado."
                    )
                else:
                    reply = (
                        "Não consegui entender direito qual é o problema. "
                        "Pode me explicar com mais detalhes o que está acontecendo "
                        "(por exemplo: buraco na rua, poste apagado, lixo acumulado, esgoto ou calçada quebrada)?"
                    )
            return await self._build_response(session, reply)

        if session.stage == ConversationStage.CONFIRMING_CATEGORY:
            if is_affirmative(msg):
                if not get_next_missing_field_question(session.draft):
                    return await self._prepare_confirmation_summary(session)
                session.stage = ConversationStage.COLLECTING_DETAILS
                reply = f"Combinado! {self._next_step_prompt(session, payload)}"
            else:
                manual_cat = extract_category_from_text(msg)
                if manual_cat:
                    session.draft.category = manual_cat
                    session.draft.suggested_priority = calculate_priority(
                        manual_cat, session.draft.description or msg
                    )
                    if not get_next_missing_field_question(session.draft):
                        return await self._prepare_confirmation_summary(session)
                    session.stage = ConversationStage.COLLECTING_DETAILS
                    reply = f"Certo, entendi! {self._next_step_prompt(session, payload)}"
                else:
                    session.clarification_attempts += 1
                    if session.clarification_attempts >= 2:
                        session.stage = ConversationStage.HUMAN_ESCALATION
                        session.draft.requires_human_review = True
                        reply = (
                            "Vou encaminhar seu relato para um atendente verificar manualmente, tudo bem?"
                        )
                    else:
                        reply = (
                            "Certo! Me diz com suas palavras qual é o problema: "
                            "buraco na rua, iluminação, lixo, esgoto, alagamento, calçada ou árvore?"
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
                    if not is_valid_location_input(msg):
                        session.clarification_attempts += 1
                        if session.clarification_attempts >= 3:
                            session.stage = ConversationStage.CLOSED
                            return await self._build_response(
                                session,
                                "Encerrei este atendimento porque não recebi um endereço válido. Quando quiser registrar de verdade, é só abrir uma nova conversa!",
                            )
                        return await self._build_response(
                            session,
                            "Não consegui identificar um endereço válido aí. Me informe o nome da rua, avenida ou bairro onde o problema está (ex.: *Rua da Matriz, Centro*).",
                        )
                    session.draft.problem_location_text = msg
                    session.clarification_attempts = 0
                elif prev_loc and not prev_ref and not session.draft.reference_point:
                    if not is_valid_reference_input(msg):
                        return await self._build_response(
                            session,
                            "Preciso de um ponto de referência real perto do local (como um número de casa, praça, escola ou padaria).",
                        )
                    session.draft.reference_point = msg
                elif prev_loc and prev_ref and not prev_time and not session.draft.occurrence_time:
                    if not is_valid_time_input(msg):
                        return await self._build_response(
                            session,
                            "Não entendi o tempo. Faz quanto tempo mais ou menos que isso está acontecendo (ex.: *há 3 dias*, *desde ontem*, *2 semanas*)?",
                        )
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
                    f"Pronto! Sua solicitação foi registrada com sucesso (protocolo **{protocol_number}**). "
                    "Você pode acompanhar o andamento a qualquer momento por aqui."
                )
            elif is_negative(msg):
                session.stage = ConversationStage.CLOSED
                reply = "Tudo bem, cancelei o registro. Se precisar relatar outro problema, estou por aqui."
            else:
                reply = "Posso confirmar e enviar esse registro? Responda **sim** para enviar ou **não** para cancelar."
            return await self._build_response(session, reply, protocol_number=protocol_number)

        if session.stage == ConversationStage.HUMAN_ESCALATION:
            reply = (
                "Seu relato já foi encaminhado para nossa equipe analisar e dar andamento."
            )
            return await self._build_response(session, reply)

        reply = "Este atendimento já foi encerrado. Inicie uma nova conversa para relatar outro problema."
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
                f"\n⚠️ Já existe um registro parecido nesse local "
                f"(Protocolo **{first_dup['protocol_number']}**). "
                "Deseja enviar mesmo assim?\n"
            )

        session.stage = ConversationStage.CONFIRMING_REPORT
        reply = (
            f"{prefix}{dup_notice}"
            "Anotei tudo aqui! Confere se está certinho:\n"
            f"• **O que aconteceu:** {session.draft.description}\n"
            f"• **Onde fica:** {session.draft.problem_location_text}\n"
            f"• **Referência:** {session.draft.reference_point}\n"
            f"• **Desde quando:** {session.draft.occurrence_time}\n\n"
            "Posso confirmar e enviar? (Responda *sim* ou *não*)."
        )
        return await self._build_response(session, reply)

    def _next_step_prompt(self, session: SessionState, payload: ChatRequest) -> str:
        if not session.draft.problem_location_text and not session.draft.location_confirmed:
            if payload.user_gps is not None:
                return (
                    "Vi a localização aproximada do seu celular. "
                    "O problema fica aí onde você está agora ou prefere digitar o nome da rua e bairro?"
                )
        q = get_next_missing_field_question(session.draft)
        return q or ""

    async def _handle_tracking(self, session: SessionState, msg: str) -> ChatResponse:
        session.stage = ConversationStage.TRACKING
        complaints = await self.backend_client.get_user_complaints(session.authenticated_user_id)
        code = extract_protocol_code(msg)

        if not complaints:
            reply = "Você ainda não tem nenhuma solicitação registrada por aqui."
            return await self._build_response(session, reply)

        if code:
            matched = [c for c in complaints if c.get("protocol_number", "").upper() == code]
            if matched:
                rec = matched[0]
                reply = (
                    f"📋 **Protocolo {rec['protocol_number']}**\n"
                    f"• **Local:** {rec['problem_location_text']}\n"
                    f"• **Situação:** {rec['status']}"
                )
            else:
                reply = f"Não encontrei o protocolo **{code}** na sua conta."
            return await self._build_response(session, reply, protocol_number=code)

        lines = [
            f"• **{c['protocol_number']}** — {c['problem_location_text']} (*{c['status']}*)"
            for c in complaints
        ]
        reply = "Aqui estão suas solicitações registradas:\n" + "\n".join(lines)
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