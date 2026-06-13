from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Reference(BaseModel):
    file: str = Field(..., description="Source filename")
    start_line: int = Field(..., ge=0, description="Starting line number of the referenced code")
    end_line: int = Field(..., ge=0, description="Ending line number of the referenced code")


class MentorResponse(BaseModel):
    query: str = Field(..., description="The original user question")
    explanation: str = Field(..., description="The mentor's answer or reasoning")
    references: List[Reference] = Field(default_factory=list, description="List of code references used in the response")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Estimated confidence score")
