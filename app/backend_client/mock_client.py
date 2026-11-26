from datetime import datetime, timezone
from typing import Any, Dict, List
import uuid
from app.api.schemas import ComplaintDraft
from app.backend_client.client import BaseBackendClient


class MockBackendClient(BaseBackendClient):
    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = [
            {
                "protocol_number": "URB-2026-0001",
                "user_id": "user_demo_1",
                "category": "Buracos e danos nas vias",
                "description": "Buraco grande no asfalto próximo ao cruzamento",
                "problem_location_text": "Rua da Aurora, Boa Vista",
                "suggested_priority": "Alta",
                "status": "Em análise pela equipe técnica",
                "updated_at": "2026-11-20T10:30:00Z",
            }
        ]

    async def find_potential_duplicates(
        self, category: str, location_text: str
    ) -> List[Dict[str, Any]]:
        loc_lower = location_text.lower()
        return [
            rec
            for rec in self._records
            if rec["category"] == category and loc_lower in rec["problem_location_text"].lower()
        ]

    async def create_complaint(
        self, authenticated_user_id: str, draft: ComplaintDraft
    ) -> Dict[str, Any]:
        protocol = f"URB-2026-{uuid.uuid4().hex[:4].upper()}"
        record = {
            "protocol_number": protocol,
            "user_id": authenticated_user_id,
            **draft.model_dump(mode="json"),
            "status": "Registrada - Aguardando triagem",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._records.append(record)
        return record

    async def get_user_complaints(self, authenticated_user_id: str) -> List[Dict[str, Any]]:
        return [rec for rec in self._records if rec["user_id"] == authenticated_user_id]
