import pytest
from httpx import ASGITransport, AsyncClient
from app.main import create_app


@pytest.mark.asyncio
async def test_full_complaint_registration_and_tracking():
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Saudação
            r1 = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_test_01",
                    "authenticated_user_id": "user_rafael",
                    "message": "Olá",
                },
            )
            assert r1.status_code == 200
            assert r1.json()["stage"] == "CLASSIFYING"

            # 2. Relato de Saneamento e esgoto (confiança intermediária 0.5488 -> pede confirmação)
            r2 = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_test_01",
                    "authenticated_user_id": "user_rafael",
                    "message": "Tem um esgoto estourado a céu aberto na Rua do Sol perto da praça há 3 dias",
                },
            )
            data2 = r2.json()
            assert data2["stage"] == "CONFIRMING_CATEGORY"
            assert data2["draft"]["category"] == "Saneamento e esgoto"
            assert data2["draft"]["suggested_priority"] == "Urgente"
            assert "Rua do Sol" in data2["draft"]["problem_location_text"]
            assert data2["draft"]["reference_point"] is not None
            assert data2["draft"]["occurrence_time"] is not None

            # 3. Confirma a categoria -> como todos os detalhes já foram extraídos, avança direto para CONFIRMING_REPORT
            r3 = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_test_01",
                    "authenticated_user_id": "user_rafael",
                    "message": "Sim",
                },
            )
            assert r3.json()["stage"] == "CONFIRMING_REPORT"

            # 4. Confirmação final e geração de protocolo
            r4 = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_test_01",
                    "authenticated_user_id": "user_rafael",
                    "message": "Sim, pode registrar",
                },
            )
            data4 = r4.json()
            assert data4["stage"] == "CLOSED"
            protocol = data4["protocol_number"]
            assert protocol is not None and protocol.startswith("URB-2026-")

            # 5. Consulta de protocolo (Tracking) em nova sessão
            r5 = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_test_02",
                    "authenticated_user_id": "user_rafael",
                    "message": f"Quero acompanhar o protocolo {protocol}",
                },
            )
            assert r5.json()["stage"] == "TRACKING"
            assert protocol in r5.json()["reply"]


@pytest.mark.asyncio
async def test_high_confidence_gps_consent_and_session_isolation():
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/api/v1/chat",
                json={"session_id": "sess_gps", "authenticated_user_id": "user_a", "message": "Oi"},
            )
            # Relato direto de alta confiança
            r_relato = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_gps",
                    "authenticated_user_id": "user_a",
                    "message": "Manutenção em lâmpada apagada no poste",
                    "user_gps": {"latitude": -8.04756, "longitude": -34.87700, "accuracy_meters": 12.0},
                },
            )
            assert r_relato.json()["stage"] == "COLLECTING_DETAILS"
            assert "localização aproximada" in r_relato.json()["reply"].lower()
            assert r_relato.json()["draft"]["location_confirmed"] is False

            # Usuário confirma GPS
            r_confirm_gps = await client.post(
                "/api/v1/chat",
                json={
                    "session_id": "sess_gps",
                    "authenticated_user_id": "user_a",
                    "message": "Sim",
                    "user_gps": {"latitude": -8.04756, "longitude": -34.87700, "accuracy_meters": 12.0},
                },
            )
            assert r_confirm_gps.json()["draft"]["location_confirmed"] is True

            # Tentativa de acesso por outro usuário na mesma sessão deve retornar 403
            r_forbidden = await client.post(
                "/api/v1/chat",
                json={"session_id": "sess_gps", "authenticated_user_id": "user_intruso", "message": "Oi"},
            )
            assert r_forbidden.status_code == 403
