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
            assert data2["stage"] == "CONFIRMING_REPORT"
            assert data2["draft"]["suggested_priority"] == "Urgente"
