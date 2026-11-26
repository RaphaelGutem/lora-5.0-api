from abc import ABC, abstractmethod
from typing import Any, Dict, List
import httpx
from app.api.schemas import ComplaintDraft


class BaseBackendClient(ABC):
    @abstractmethod
    async def find_potential_duplicates(
        self, category: str, location_text: str
    ) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    async def create_complaint(
        self, authenticated_user_id: str, draft: ComplaintDraft
    ) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def get_user_complaints(self, authenticated_user_id: str) -> List[Dict[str, Any]]:
        pass


class HttpBackendClient(BaseBackendClient):
    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def find_potential_duplicates(
        self, category: str, location_text: str
    ) -> List[Dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/complaints/search",
                params={"category": category, "location": location_text},
            )
            resp.raise_for_status()
            return resp.json()

    async def create_complaint(
        self, authenticated_user_id: str, draft: ComplaintDraft
    ) -> Dict[str, Any]:
        payload = {
            "user_id": authenticated_user_id,
            **draft.model_dump(mode="json"),
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/complaints", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def get_user_complaints(self, authenticated_user_id: str) -> List[Dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(
                f"{self.base_url}/users/{authenticated_user_id}/complaints"
            )
            resp.raise_for_status()
            return resp.json()
