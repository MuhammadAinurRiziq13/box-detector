"""
schemas.py
==========
Pydantic response models untuk endpoint /analyze.
"""

from pydantic import BaseModel, model_validator


class AnalyzeResponse(BaseModel):
    """Response sukses dari POST /analyze."""

    inside_box: int
    outside_box: int
    total: int

    @model_validator(mode="after")
    def check_total(self) -> "AnalyzeResponse":
        if self.total != self.inside_box + self.outside_box:
            raise ValueError(
                f"total ({self.total}) harus sama dengan "
                f"inside_box ({self.inside_box}) + outside_box ({self.outside_box})"
            )
        return self


class ErrorResponse(BaseModel):
    """Response error dari POST /analyze (HTTP 400)."""

    error: str
