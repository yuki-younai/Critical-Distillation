from pydantic import BaseModel
from typing import Dict, Any


class StepRequestBody(BaseModel):
    id: int
    action: str


class ResetRequestBody(BaseModel):
    id: int
    game: int
    world_type: str


class CloneRequestBody(BaseModel):
    source_id: int


class CloneResponse(BaseModel):
    id: int
    success: bool
    error: str = None
