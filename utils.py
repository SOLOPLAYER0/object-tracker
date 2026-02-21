import os
import cv2
import numpy as np
from datetime import datetime
from PIL import Image
import sqlite3
from sentence_transformers import SentenceTransformer
import torch

# Load CLIP embedding model (once)
EMBED_MODEL = None
def load_clip_model(device="cuda" if torch.cuda.is_available() else "cpu"):
    global EMBED_MODEL
    if EMBED_MODEL is None:
        EMBED_MODEL = SentenceTransformer("clip-ViT-B-32", device=device)
    return EMBED_MODEL

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_crop_and_get_path(frame, bbox, out_dir, prefix):
    """
    bbox = [x1, y1, x2, y2] ints
    returns saved path
    """
    ensure_dir(out_dir)
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    # clamp
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w-1, x2), min(h-1, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        # fallback save entire frame small thumbnail
        crop = cv2.resize(frame, (224,224))
    filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    path = os.path.join(out_dir, filename)
    cv2.imwrite(path, crop)
    return path

def draw_bbox_on_frame(frame, bbox, label, color=(0,255,0), thickness=2):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1,y1),(x2,y2), color, thickness)
    cv2.putText(frame, label, (x1, max(0,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# SQLite helpers
def init_db(db_path="detections.db"):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id TEXT,
        timestamp TEXT,
        label TEXT,
        confidence REAL,
        bbox TEXT,          -- stored as 'x1,y1,x2,y2'
        crop_path TEXT,
        frame_path TEXT,
        embedding BLOB
    )
    """)
    conn.commit()
    return conn

def insert_detection(conn, camera_id, timestamp, label, confidence, bbox, crop_path, frame_path, embedding):
    c = conn.cursor()
    bbox_s = ",".join(map(str, bbox))
    # embedding -> bytes
    emb_bytes = embedding.tobytes()
    c.execute("""
    INSERT INTO detections (camera_id, timestamp, label, confidence, bbox, crop_path, frame_path, embedding)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (camera_id, timestamp, label, confidence, bbox_s, crop_path, frame_path, emb_bytes))
    conn.commit()
    return c.lastrowid

def load_all_embeddings(conn):
    # returns list of (id, embedding np.array)
    c = conn.cursor()
    rows = c.execute("SELECT id, embedding FROM detections").fetchall()
    res = []
    for rid, emb_blob in rows:
        if emb_blob is None:
            continue
        arr = np.frombuffer(emb_blob, dtype=np.float32)
        res.append((rid, arr))
    return res

def bbox_from_str(s):
    return list(map(int, s.split(",")))
