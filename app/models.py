from enum import Enum
from pydantic import BaseModel, Field, model_validator


class Fit(str, Enum):
    slim = "slim"
    regular = "regular"
    relaxed = "relaxed"


class Measurements(BaseModel):
    neck: float = Field(gt=25, lt=60)
    chest: float = Field(gt=65, lt=180)
    waist: float = Field(gt=55, lt=180)
    shoulder_width: float = Field(gt=30, lt=70)
    arm_length: float = Field(gt=40, lt=90)
    bicep: float = Field(gt=20, lt=65)
    back_length: float = Field(default=78, gt=50, lt=110)

    @model_validator(mode="after")
    def plausible(self):
        if self.neck >= self.chest * 0.75:
            raise ValueError("neck/chest ratio is implausible")
        if self.bicep >= self.chest * 0.6:
            raise ValueError("bicep/chest ratio is implausible")
        return self


class PatternRequest(BaseModel):
    measurements: Measurements
    template_id: str = "classic_dress_shirt"
    fit: Fit = Fit.regular


class Piece(BaseModel):
    name: str
    points_cm: list[tuple[float, float]]
    cut_quantity: int


class PatternResponse(BaseModel):
    pattern_id: str
    pieces: list[Piece]
    metadata: dict
    svg: str

