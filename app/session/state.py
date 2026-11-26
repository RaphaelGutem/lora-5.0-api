from datetime import datetime, timezone
from typing import List
from pydantic import BaseModel, Field
from app.api.schemas import ComplaintDraft, ConversationStage


class TurnRecord(BaseModel):
    role: str
    content: str


class SessionState(BaseModel):
    session_id: str
    authenticated_user_id: str
    stage: ConversationStage = ConversationStage.GREETING
    draft: ComplaintDraft = Field(default_factory=ComplaintDraft)
    history: List[TurnRecord] = Field(default_factory=list)
    clarification_attempts: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def add_turn(self, role: str, content: str, max_turns: int = 12) -> None:
        self.history.append(TurnRecord(role=role, content=content))
        if len(self.history) > max_turns:
            self.history = self.history[-max_turns:]
        self.updated_at = datetime.now(timezone.utc)
