from fastapi import FastAPI
from .api import api_router # Import the router
from .recognition_core import CORE # Import the initialized CORE
import sys
app = FastAPI(
    title="Face Recognition Microservice (ArcFace/RetinaFace)",
    version="1.0.0",
    description="A service for face detection and recognition using DeepFace/RetinaFace and ArcFace.",
)

# Include all endpoints from the API router
app.include_router(api_router)

@app.get("/", tags=["Status"])
def read_root():
    return {"status": "Service is running", "gallery_size": len(CORE.gallery_data) if CORE else "Error"}


