import numpy as np
import pickle
import sqlite3
import cv2
# from scipy.datasets import face
from scipy.spatial.distance import cosine
from retinaface import RetinaFace
from pathlib import Path
from datetime import datetime
import onnxruntime as ort
import faiss
DB_NAME = "face_recognition_gallery.db"
SIMILARITY_THRESHOLD = 0.50
TARGET_SIZE = (112, 112)

GALLERY_DB_PATH = Path("data") / DB_NAME
ONNX_MODEL_PATH = Path("app") / "arcface_mbf.onnx"

POST_PROCESS_MIN_SIZE = (48, 48)
POST_PROCESS_BLUR_THRESHOLD = 100.0


class RecognitionCore:

    def __init__(self):

        # Load ONNX session
        self.session = ort.InferenceSession(
            str(ONNX_MODEL_PATH),
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        print("Initializing Recognition Core...")
        print("ONNX model inputs:", self.session.get_inputs())
        print("Input name:", self.input_name)
        print("Input shape:", self.session.get_inputs()[0].shape)

        # Load gallery
        self.gallery_data = []
        self.faiss_index = None
        self.load_gallery_embeddings()
        self.build_faiss()
        print(f"Loaded {len(self.gallery_data)} embeddings from DB")

        # Benchmark once
        latency, fps = self.benchmark_inference()
        print(f"ONNX Latency: {latency:.2f} ms, FPS: {fps:.2f}")

    # --------------------------
    # Load DB embeddings
    # --------------------------
    def load_gallery_embeddings(self):
        if not GALLERY_DB_PATH.exists():
            print(f"⚠ DB not found at {GALLERY_DB_PATH}")
            return

        conn = sqlite3.connect(GALLERY_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name, embedding FROM gallery")
        rows = cursor.fetchall()
        conn.close()

        self.gallery_data = []
        for name, blob in rows:
            emb = pickle.loads(blob)
            self.gallery_data.append({"name": name, "embedding": emb})
    def build_faiss(self):
        if len(self.gallery_data) == 0:
            self.faiss_index = None
            self.faiss_index = []
            return
        dim = len(self.gallery_data[0]["embedding"])

        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_labels = []

        for item in self.gallery_data:
            emb = item["embedding"].reshape(1, -1).astype(np.float32)
            self.faiss_index.add(emb)
            self.faiss_labels.append(item["name"])

        print(f"✅ FAISS index built: {len(self.faiss_labels)} vectors")
            
    # --------------------------
    # Enrollment
    # --------------------------
    def enroll_identity(self, name, embedding, img_path):
        conn = sqlite3.connect(GALLERY_DB_PATH)
        cursor = conn.cursor()
        blob = pickle.dumps(embedding)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute("""
            INSERT INTO gallery (name, image_path, embedding, timestamp)
            VALUES (?, ?, ?, ?)
        """, (name, img_path, blob, ts))

        conn.commit()
        conn.close()
        self.load_gallery_embeddings()
        self.build_faiss()

    # --------------------------
    # Post-processing filters
    # --------------------------
    def is_face_quality_good(self, face_crop):
        if face_crop.shape[0] < POST_PROCESS_MIN_SIZE[0] or face_crop.shape[1] < POST_PROCESS_MIN_SIZE[1]:
            return False

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return blur_score >= POST_PROCESS_BLUR_THRESHOLD

    # --------------------------
    # Detection + Alignment
    # --------------------------
    def detect_and_align_face(self, img_array):
        try:
            faces = RetinaFace.extract_faces(img_array, align=True, threshold=0.9)
            if not faces:
                return None, "NO_FACE_DETECTED"

            face = faces[0]

            if not self.is_face_quality_good(face):
                return None, "POOR_QUALITY"

            face_resized = cv2.resize(face, TARGET_SIZE)
            return face_resized, "SUCCESS"

        except Exception:
            return None, "DETECTION_ERROR"

    # --------------------------
    # ONNX Embedding Extraction
    # --------------------------
    def get_embedding(self, face):
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Normalize [-1,1]
        img = (rgb.astype(np.float32) / 127.5) - 1.0

        # ONNX MODEL EXPECTS NHWC --> (1, 112, 112, 3)
        img_tensor = np.expand_dims(img, axis=0).astype(np.float32)

        output = self.session.run(
            [self.output_name],
            {self.input_name: img_tensor}
        )[0][0]

        return output / np.linalg.norm(output)


    # --------------------------
    # Recognition
    # --------------------------
    def recognize_face(self, query_emb):
        if self.faiss_index is None:
            return {"identity": "Unknown", "confidence": 0.0, "status": "EMPTY_GALLERY"}
        q = query_emb.reshape(1, -1).astype(np.float32)
        D, I = self.faiss_index.search(q, k=5)
        best_sim = float(D[0][0])
        best_idx = int(I[0][0])
        best_name = self.faiss_labels[best_idx]

        status = "MATCH_FOUND" if best_sim >= SIMILARITY_THRESHOLD else "UNKNOWN_PERSON"
        identity = best_name if status == "MATCH_FOUND" else "Unknown"

        # Build top-k output
        top_k = []
        for sim, idx in zip(D[0], I[0]):
            top_k.append((self.faiss_labels[int(idx)], float(sim)))

        return {
            "identity": identity,
            "confidence": best_sim,
            "status": status,
            "top_k": top_k
        }

    # --------------------------
    # Benchmark
    # --------------------------
    def benchmark_inference(self, runs=30):
        dummy = np.random.rand(1, 112, 112, 3).astype(np.float32)

        for _ in range(5):
            self.session.run([self.output_name], {self.input_name: dummy})

        times = []
        for _ in range(runs):
            t1 = datetime.now().timestamp()
            self.session.run([self.output_name], {self.input_name: dummy})
            t2 = datetime.now().timestamp()
            times.append((t2 - t1) * 1000)

        avg = np.mean(times)
        fps = 1000 / avg
        return avg, fps


try:
    CORE = RecognitionCore()
except Exception as e:
    print("FATAL:", e)
    CORE = None










# class RecognitionCore:
  
#     def __init__(self):
#         print("Initializing Recognition Core...")
#         self.gallery_data = []
#         self.load_gallery_embeddings()
#         # Initialize DeepFace/ArcFace model on startup
#         # This pre-loads the model weights, making API calls fast.
#         self.model = DeepFace.build_model(model_name=MODEL_NAME)
#         print(f"✅ ArcFace model ({MODEL_NAME}) loaded.")
#         print(f"✅ Loaded {len(self.gallery_data)} embeddings from DB.")

#     def load_gallery_embeddings(self):
#         """Loads all embeddings and metadata from the SQLite database."""
#         if not GALLERY_DB_PATH.exists():
#             print(f"⚠️ Warning: Database file not found at {GALLERY_DB_PATH}")
#             return
            
#         conn = sqlite3.connect(GALLERY_DB_PATH)
#         cursor = conn.cursor()
        
#         # Retrieve name and embedding
#         cursor.execute("SELECT name, embedding FROM gallery")
#         gallery_data = cursor.fetchall()
#         conn.close()

#         self.gallery_data = []
#         for name, serialized_emb in gallery_data:
#             # Deserialize the BLOB back into a NumPy array
#             embedding = pickle.loads(serialized_emb)
#             self.gallery_data.append({
#                 'name': name,
#                 'embedding': embedding
#             })

#     def enroll_identity(self, identity_name: str, embedding: np.ndarray, image_path: str) -> None:
#         """Adds a new embedding to the database and reloads the in-memory gallery."""
#         conn = sqlite3.connect(GALLERY_DB_PATH)
#         cursor = conn.cursor()
        
#         serialized_embedding = pickle.dumps(embedding)
#         current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
#         cursor.execute("""
#         INSERT INTO gallery (name, image_path, embedding, timestamp)
#         VALUES (?, ?, ?, ?)
#         """, (identity_name, image_path, serialized_embedding, current_time))
        
#         conn.commit()
#         conn.close()
        
#         # Reload the in-memory gallery data for immediate use
#         self.load_gallery_embeddings()

#     def detect_and_align_face(self, img_array: np.ndarray):
#         """Detects, aligns, and extracts the crop for recognition."""
#         try:
#             # We use RetinaFace.extract_faces for both detection and alignment
#             detected_faces = RetinaFace.extract_faces(
#                 img_path = img_array, 
#                 align = True, 
#                 threshold = 0.9 # Using a high threshold for recognition pipeline
#             )
            
#             if not detected_faces:
#                 return None, "NO_FACE_DETECTED"
            
#             # Take the first detected face and resize it to ArcFace input size
#             aligned_face_crop = detected_faces[0]
#             resized_face = cv2.resize(aligned_face_crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)
            
#             return resized_face, "SUCCESS"
            
#         except Exception as e:
#             print(f"Detection/Alignment Error: {e}")
#             return None, "DETECTION_ERROR"

#     def recognize_face(self, query_emb: np.ndarray):
#         """Performs nearest neighbor search and applies threshold."""
        
#         match_results = []
        
#         for item in self.gallery_data:
#             gallery_embedding = item['embedding']
            
#             # Cosine Distance (d = 1 - sim). We want max similarity (min distance).
#             cosine_dist = cosine(query_emb, gallery_embedding)
#             cosine_sim = 1.0 - cosine_dist
            
#             match_results.append((item['name'], cosine_sim))

#         match_results.sort(key=lambda x: x[1], reverse=True)
        
#         if not match_results:
#             return {'identity': "Unknown", 'confidence': 0.0, 'status': "EMPTY_GALLERY"}

#         best_name, best_similarity = match_results[0]
        
#         status = "UNKNOWN_PERSON"
#         if best_similarity >= SIMILARITY_THRESHOLD:
#             status = "MATCH_FOUND"

#         return {
#             'identity': best_name if status == "MATCH_FOUND" else "Unknown",
#             'confidence': float(best_similarity), # Convert np.float32 to standard float
#             'status': status,
#             'top_k': match_results[:5]
#         }

# # Instantiate the core logic globally (this runs ONCE at FastAPI startup)
# try:
#     CORE = RecognitionCore()
# except Exception as e:
#     print(f"FATAL ERROR during Core Initialization: {e}")
#     CORE = None # Failsafe



