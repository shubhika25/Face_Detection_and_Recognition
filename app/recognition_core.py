import numpy as np
import pickle
import sqlite3
import cv2
from scipy.spatial.distance import cosine
from deepface import DeepFace
from retinaface import RetinaFace
from pathlib import Path
from datetime import datetime


DB_NAME = 'face_recognition_gallery.db'
MODEL_NAME = "ArcFace"
SIMILARITY_THRESHOLD = 0.50 # Threshold for declaring a match
TARGET_SIZE = (112, 112)
GALLERY_DB_PATH = Path("data") / DB_NAME 

class RecognitionCore:
  
    def __init__(self):
        print("Initializing Recognition Core...")
        self.gallery_data = []
        self.load_gallery_embeddings()
        # Initialize DeepFace/ArcFace model on startup
        # This pre-loads the model weights, making API calls fast.
        self.model = DeepFace.build_model(model_name=MODEL_NAME)
        print(f"✅ ArcFace model ({MODEL_NAME}) loaded.")
        print(f"✅ Loaded {len(self.gallery_data)} embeddings from DB.")

    def load_gallery_embeddings(self):
        """Loads all embeddings and metadata from the SQLite database."""
        if not GALLERY_DB_PATH.exists():
            print(f"⚠️ Warning: Database file not found at {GALLERY_DB_PATH}")
            return
            
        conn = sqlite3.connect(GALLERY_DB_PATH)
        cursor = conn.cursor()
        
        # Retrieve name and embedding
        cursor.execute("SELECT name, embedding FROM gallery")
        gallery_data = cursor.fetchall()
        conn.close()

        self.gallery_data = []
        for name, serialized_emb in gallery_data:
            # Deserialize the BLOB back into a NumPy array
            embedding = pickle.loads(serialized_emb)
            self.gallery_data.append({
                'name': name,
                'embedding': embedding
            })

    def enroll_identity(self, identity_name: str, embedding: np.ndarray, image_path: str) -> None:
        """Adds a new embedding to the database and reloads the in-memory gallery."""
        conn = sqlite3.connect(GALLERY_DB_PATH)
        cursor = conn.cursor()
        
        serialized_embedding = pickle.dumps(embedding)
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute("""
        INSERT INTO gallery (name, image_path, embedding, timestamp)
        VALUES (?, ?, ?, ?)
        """, (identity_name, image_path, serialized_embedding, current_time))
        
        conn.commit()
        conn.close()
        
        # Reload the in-memory gallery data for immediate use
        self.load_gallery_embeddings()

    def detect_and_align_face(self, img_array: np.ndarray):
        """Detects, aligns, and extracts the crop for recognition."""
        try:
            # We use RetinaFace.extract_faces for both detection and alignment
            detected_faces = RetinaFace.extract_faces(
                img_path = img_array, 
                align = True, 
                threshold = 0.9 # Using a high threshold for recognition pipeline
            )
            
            if not detected_faces:
                return None, "NO_FACE_DETECTED"
            
            # Take the first detected face and resize it to ArcFace input size
            aligned_face_crop = detected_faces[0]
            resized_face = cv2.resize(aligned_face_crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)
            
            return resized_face, "SUCCESS"
            
        except Exception as e:
            print(f"Detection/Alignment Error: {e}")
            return None, "DETECTION_ERROR"

    def recognize_face(self, query_emb: np.ndarray):
        """Performs nearest neighbor search and applies threshold."""
        
        match_results = []
        
        for item in self.gallery_data:
            gallery_embedding = item['embedding']
            
            # Cosine Distance (d = 1 - sim). We want max similarity (min distance).
            cosine_dist = cosine(query_emb, gallery_embedding)
            cosine_sim = 1.0 - cosine_dist
            
            match_results.append((item['name'], cosine_sim))

        match_results.sort(key=lambda x: x[1], reverse=True)
        
        if not match_results:
            return {'identity': "Unknown", 'confidence': 0.0, 'status': "EMPTY_GALLERY"}

        best_name, best_similarity = match_results[0]
        
        status = "UNKNOWN_PERSON"
        if best_similarity >= SIMILARITY_THRESHOLD:
            status = "MATCH_FOUND"

        return {
            'identity': best_name if status == "MATCH_FOUND" else "Unknown",
            'confidence': float(best_similarity), # Convert np.float32 to standard float
            'status': status,
            'top_k': match_results[:5]
        }

# Instantiate the core logic globally (this runs ONCE at FastAPI startup)
try:
    CORE = RecognitionCore()
except Exception as e:
    print(f"FATAL ERROR during Core Initialization: {e}")
    CORE = None # Failsafe