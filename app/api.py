# from fastapi import APIRouter, UploadFile, File, HTTPException, status
# from typing import List
# import numpy as np
# import cv2
# import io
# from .recognition_core import CORE, MODEL_NAME, TARGET_SIZE, GALLERY_DB_PATH
# from .models import FaceDetectionOutput, RecognitionResult
# from retinaface import RetinaFace
# from deepface import DeepFace
# from datetime import datetime

# api_router = APIRouter()

# # --- Utility Function to Convert UploadFile to OpenCV Array ---
# async def load_image_from_upload(file: UploadFile) -> np.ndarray:
#     """Reads uploaded file bytes and converts to an OpenCV NumPy array (BGR format)."""
#     contents = await file.read()
#     nparr = np.frombuffer(contents, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#     if img is None:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail="Could not decode image file."
#         )
#     return img

# # =================================================================
# # EP-1: /detect (Face Detection)
# # =================================================================
# @api_router.post("/detect", response_model=List[FaceDetectionOutput], tags=["Detection"])
# async def detect_face_endpoint(file: UploadFile = File(...)):
#     """Runs RetinaFace detection on the uploaded image and returns bounding boxes."""
#     img_array = await load_image_from_upload(file)
    
#     # RetinaFace.detect_faces returns a dict of results
#     detections = RetinaFace.detect_faces(img_array)
    
#     if not isinstance(detections, dict):
#         return []

#     results = []
#     for face_data in detections.values():
#         score = face_data.get('score', 0.0)
#         # Bounding box is vgg_box: [x1, y1, x2, y2]
#         bbox = face_data.get('vgg_box', [0, 0, 0, 0])
#         results.append(FaceDetectionOutput(box=tuple(bbox), score=score))
        
#     return results

# # =================================================================
# # EP-2: /recognize (Face Recognition)
# # =================================================================
# @api_router.post("/recognize", response_model=RecognitionResult, tags=["Recognition"])
# async def recognize_face_endpoint(file: UploadFile = File(...)):
#     """Performs end-to-end recognition on the uploaded image."""
#     if not CORE:
#         raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
#     # 1. Load Image
#     img_array = await load_image_from_upload(file)
    
#     # 2. Detect & Align Face
#     aligned_face, status_msg = CORE.detect_and_align_face(img_array)

#     if aligned_face is None:
#         # Return a standard "Unknown" result if detection fails
#         return RecognitionResult(identity="Unknown", confidence=0.0, status=status_msg, top_k=[])

#     # 3. Feature Extraction
#     try:
#         embedding_objs = DeepFace.represent(
#             img_path = aligned_face, 
#             model_name = MODEL_NAME,
#             enforce_detection = False # Use our pre-aligned crop
#         )
#         query_emb = np.array(embedding_objs[0]['embedding'])
#     except Exception:
#         raise HTTPException(status_code=500, detail="Feature extraction failed on the detected face.")

#     # 4. Matching
#     recognition_result = CORE.recognize_face(query_emb)
    
#     # Convert dict to Pydantic model for proper validation
#     return RecognitionResult(**recognition_result)

# # =================================================================
# # EP-3: /add_identity (Enrollment)
# # =================================================================
# @api_router.post("/add_identity", tags=["Enrollment"])
# async def add_identity_endpoint(
#     identity_name: str,
#     file: UploadFile = File(...)
# ):
#     """Enrolls a new face into the gallery database."""
#     if not CORE:
#         raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
#     img_array = await load_image_from_upload(file)

#     # 1. Detect & Align Face
#     aligned_face, status_msg = CORE.detect_and_align_face(img_array)
#     if aligned_face is None:
#         raise HTTPException(status_code=400, detail=f"Enrollment failed: {status_msg}")

#     # 2. Feature Extraction
#     try:
#         embedding_objs = DeepFace.represent(
#             img_path = aligned_face, 
#             model_name = MODEL_NAME,
#             enforce_detection = False # Use our pre-aligned crop
#         )
#         embedding = np.array(embedding_objs[0]['embedding'])
#     except Exception:
#         raise HTTPException(status_code=500, detail="Feature extraction failed during enrollment.")

#     # 3. Store in DB
#     # For a persistent system, you'd save the original image, but for this task,
#     # we just need to ensure the DB is updated. We'll use a placeholder path.
#     temp_save_path = f"ENROLLED_BY_API/{identity_name}_{datetime.now().strftime('%H%M%S')}.jpg"
    
#     CORE.enroll_identity(identity_name, embedding, temp_save_path)
    
#     return {
#         "status": "Success", 
#         "message": f"Identity '{identity_name}' enrolled and gallery reloaded.",
#         "gallery_size": len(CORE.gallery_data),
#         "embedding_size": len(embedding)
#     }

# # =================================================================
# # EP-4: /list_identities (Gallery Status)
# # =================================================================
# @api_router.get("/list_identities", tags=["Status"])
# def list_identities_endpoint():
#     """Returns the current status of the face recognition gallery."""
#     if not CORE:
#         raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
#     total_embeddings = len(CORE.gallery_data)
    
#     # Get unique identities and the count of embeddings per identity
#     identity_counts = {}
#     for item in CORE.gallery_data:
#         identity_counts[item['name']] = identity_counts.get(item['name'], 0) + 1
        
#     return {
#         "database_file": str(GALLERY_DB_PATH),
#         "total_embeddings_stored": total_embeddings,
#         "unique_identities": len(identity_counts),
#         "identities_summary": identity_counts
#     }



from fastapi import APIRouter, UploadFile, File, HTTPException, status
from typing import List
import numpy as np
import cv2
import io
from .recognition_core import CORE, GALLERY_DB_PATH
from .models import FaceDetectionOutput, RecognitionResult
from retinaface import RetinaFace
from deepface import DeepFace
from datetime import datetime


api_router = APIRouter()

# --- Utility Function to Convert UploadFile to OpenCV Array ---
async def load_image_from_upload(file: UploadFile) -> np.ndarray:
    """Reads uploaded file bytes and converts to an OpenCV NumPy array (BGR format)."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image file."
        )
    return img

# =================================================================
# EP-1: /detect (Face Detection)
# =================================================================
@api_router.post("/detect", response_model=List[FaceDetectionOutput], tags=["Detection"])
async def detect_face_endpoint(file: UploadFile = File(...)):
    """Runs RetinaFace detection on the uploaded image and returns bounding boxes."""
    img_array = await load_image_from_upload(file)
    
    detections = RetinaFace.detect_faces(img_array)

    if not isinstance(detections, dict):
        return []

    results = []
    for face_data in detections.values():
        score = face_data.get("score", 0.0)

        # ✅ Correct bounding box field
        bbox = face_data.get("facial_area", [0, 0, 0, 0])

        # convert list to tuple
        results.append(
            FaceDetectionOutput(
                box=tuple(bbox),
                score=score
            )
        )
        
    return results

# =================================================================
# EP-2: /recognize (Face Recognition)
# =================================================================
@api_router.post("/recognize", response_model=RecognitionResult, tags=["Recognition"])
async def recognize_face_endpoint(file: UploadFile = File(...)):
    """Performs end-to-end recognition on the uploaded image."""
    if not CORE:
        raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
    # 1. Load Image
    img_array = await load_image_from_upload(file)
    
    # 2. Detect & Align Face
    aligned_face, status_msg = CORE.detect_and_align_face(img_array)

    if aligned_face is None:
        # Return a standard "Unknown" result if detection fails
        return RecognitionResult(identity="Unknown", confidence=0.0, status=status_msg, top_k=[])

    # 3. Feature Extraction
    try:
        query_emb = CORE.get_embedding(aligned_face)

    except Exception:
        raise HTTPException(status_code=500, detail="Feature extraction failed on the detected face.")

    # 4. Matching
    recognition_result = CORE.recognize_face(query_emb)
    
    # Convert dict to Pydantic model for proper validation
    return RecognitionResult(**recognition_result)

# =================================================================
# EP-3: /add_identity (Enrollment)
# =================================================================
@api_router.post("/add_identity", tags=["Enrollment"])
async def add_identity_endpoint(
    identity_name: str,
    file: UploadFile = File(...)
):
    """Enrolls a new face into the gallery database."""
    if not CORE:
        raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
    img_array = await load_image_from_upload(file)

    # 1. Detect & Align Face
    aligned_face, status_msg = CORE.detect_and_align_face(img_array)
    if aligned_face is None:
        raise HTTPException(status_code=400, detail=f"Enrollment failed: {status_msg}")

    # 2. Feature Extraction
    try:
        embedding = CORE.get_embedding(aligned_face)

    except Exception:
        raise HTTPException(status_code=500, detail="Feature extraction failed during enrollment.")

    # 3. Store in DB
    # For a persistent system, you'd save the original image, but for this task,
    # we just need to ensure the DB is updated. We'll use a placeholder path.
    temp_save_path = f"ENROLLED_BY_API/{identity_name}_{datetime.now().strftime('%H%M%S')}.jpg"
    
    CORE.enroll_identity(identity_name, embedding, temp_save_path)
    
    return {
        "status": "Success", 
        "message": f"Identity '{identity_name}' enrolled and gallery reloaded.",
        "gallery_size": len(CORE.gallery_data),
        "embedding_size": len(embedding)
    }

# =================================================================
# EP-4: /list_identities (Gallery Status)
# =================================================================
@api_router.get("/list_identities", tags=["Status"])
def list_identities_endpoint():
    """Returns the current status of the face recognition gallery."""
    if not CORE:
        raise HTTPException(status_code=503, detail="Recognition Core is not initialized.")
        
    total_embeddings = len(CORE.gallery_data)
    
    # Get unique identities and the count of embeddings per identity
    identity_counts = {}
    for item in CORE.gallery_data:
        identity_counts[item['name']] = identity_counts.get(item['name'], 0) + 1
        
    return {
        "database_file": str(GALLERY_DB_PATH),
        "total_embeddings_stored": total_embeddings,
        "unique_identities": len(identity_counts),
        "identities_summary": identity_counts
    }


