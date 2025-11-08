from pydantic import BaseModel
from typing import List, Tuple

# Response model for /detect
class FaceDetectionOutput(BaseModel):
    box: Tuple[int, int, int, int]
    score: float

# Response model for /recognize
class RecognitionResult(BaseModel):
    identity: str
    confidence: float
    status: str
    top_k: List[Tuple[str, float]] 