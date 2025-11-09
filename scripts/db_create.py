import sqlite3
from pathlib import Path

db_path = Path("data") / "face_recognition_gallery.db"

db_path.parent.mkdir(exist_ok=True)

conn = sqlite3.connect(db_path)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS gallery (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    image_path TEXT NOT NULL,
    embedding BLOB NOT NULL,
    timestamp TEXT
)
""")

conn.commit()
conn.close()

print("✅ Fresh DB created at", db_path)
