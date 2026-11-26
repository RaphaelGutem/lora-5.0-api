import asyncio
from datetime import datetime, timedelta, timezone
from typing import Dict
from app.session.state import SessionState


class InMemorySessionManager:
    def __init__(self, ttl_seconds: int = 900, max_sessions: int = 500) -> None:
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()
        self.ttl = timedelta(seconds=ttl_seconds)
        self.max_sessions = max_sessions

    async def get_or_create(self, session_id: str, authenticated_user_id: str) -> SessionState:
        async with self._lock:
            self._cleanup_expired_unlocked()
            existing = self._sessions.get(session_id)

            if existing is not None:
                if existing.authenticated_user_id != authenticated_user_id:
                    raise PermissionError("Sessão pertence a outro usuário autenticado.")
                existing.updated_at = datetime.now(timezone.utc)
                return existing

            if len(self._sessions) >= self.max_sessions:
                oldest_id = min(self._sessions, key=lambda sid: self._sessions[sid].updated_at)
                del self._sessions[oldest_id]

            new_session = SessionState(
                session_id=session_id,
                authenticated_user_id=authenticated_user_id,
            )
            self._sessions[session_id] = new_session
            return new_session

    async def delete(self, session_id: str, authenticated_user_id: str) -> bool:
        async with self._lock:
            existing = self._sessions.get(session_id)
            if existing is None:
                return False
            if existing.authenticated_user_id != authenticated_user_id:
                raise PermissionError("Não autorizado a encerrar esta sessão.")
            del self._sessions[session_id]
            return True

    async def active_count(self) -> int:
        async with self._lock:
            self._cleanup_expired_unlocked()
            return len(self._sessions)

    def _cleanup_expired_unlocked(self) -> None:
        now = datetime.now(timezone.utc)
        expired_ids = [
            sid for sid, state in self._sessions.items() if (now - state.updated_at) > self.ttl
        ]
        for sid in expired_ids:
            del self._sessions[sid]
