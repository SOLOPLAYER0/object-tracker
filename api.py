from flask_cors import CORS
from flask import send_from_directory, render_template_string
import pathlib, os

from flask import Flask, request, jsonify, send_file
import numpy as np
import sqlite3
from utils import init_db, load_clip_model, load_all_embeddings, bbox_from_str
from utils import draw_bbox_on_frame
import cv2, os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import tempfile

app = Flask(__name__)
# allow cross-origin requests (so UI can run on other port / phone)
CORS(app)

# base data folder (adjust if different)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_PATH = "detections.db"
conn = init_db(DB_PATH)
clip_model = load_clip_model()
# We will cache embeddings in memory for speed (load at start; refresh on demand)
def load_index(conn):
    c = conn.cursor()
    rows = c.execute("SELECT id, embedding FROM detections").fetchall()
    ids, embs = [], []
    for rid, emb_blob in rows:
        if emb_blob is None:
            continue
        arr = np.frombuffer(emb_blob, dtype=np.float32)
        ids.append(rid); embs.append(arr)
    if len(embs) == 0:
        return ids, None
    embs = np.vstack(embs)
    return ids, embs

ids_cache, embs_cache = load_index(conn)

def refresh_index():
    global ids_cache, embs_cache
    ids_cache, embs_cache = load_index(conn)

@app.route("/search/text", methods=["POST"])
def search_text():
    """
    JSON: { "query": "red bottle", "top_k": 5 }
    """
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error":"provide 'query'"}), 400
    q = data["query"]
    top_k = int(data.get("top_k", 5))
    # encode text as CLIP embedding (sentence-transformers supports text)
    q_emb = clip_model.encode(q, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    if embs_cache is None:
        return jsonify({"error":"no embeddings indexed yet"}), 404
    sims = cosine_similarity(q_emb.reshape(1,-1), embs_cache).flatten()
    idxs = sims.argsort()[::-1][:top_k]
    results = []
    c = conn.cursor()
    for i in idxs:
        rid = ids_cache[i]
        sim = float(sims[i])
        row = c.execute("SELECT camera_id, timestamp, label, confidence, bbox, crop_path, frame_path FROM detections WHERE id = ?", (rid,)).fetchone()
        if row:
            camera_id, timestamp, label, confidence, bbox_s, crop_path, frame_path = row
            bbox = bbox_from_str(bbox_s)
            results.append({
                "id": rid,
                "score": sim,
                "camera_id": camera_id,
                "timestamp": timestamp,
                "label": label,
                "confidence": confidence,
                "bbox": bbox,
                "crop_path": crop_path,
                "frame_path": frame_path
            })
    return jsonify(results)

@app.route("/media/<path:subpath>", methods=["GET"])
def media(subpath):
    # subpath examples: "crops/mycrop.jpg" or "frames/frame_1.jpg"
    # Secure-ish: ensure path stays inside DATA_DIR
    safe_path = pathlib.Path(DATA_DIR) / pathlib.Path(subpath)
    if not safe_path.exists():
        return ("Not found", 404)
    return send_from_directory(DATA_DIR, subpath, conditional=True)

# If you want to serve the frontend from the same server
@app.route("/ui")
def ui():
    # We'll provide ui.html content below; you can also save ui.html and serve it with python -m http.server
    html = open("ui.html", "r", encoding="utf-8").read()
    return render_template_string(html)


@app.route("/search/image", methods=["POST"])
def search_image():
    """
    Multipart: form field 'image' (file)
    returns top_k similar detections
    """
    if "image" not in request.files:
        return jsonify({"error":"upload image file in 'image' field"}), 400
    f = request.files["image"]
    img = f.read()
    from PIL import Image
    import io
    pil = Image.open(io.BytesIO(img)).convert("RGB")
    q_emb = clip_model.encode(pil, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    top_k = int(request.form.get("top_k", 5))
    if embs_cache is None:
        return jsonify({"error":"no embeddings indexed yet"}), 404
    sims = cosine_similarity(q_emb.reshape(1,-1), embs_cache).flatten()
    idxs = sims.argsort()[::-1][:top_k]
    results = []
    c = conn.cursor()
    for i in idxs:
        rid = ids_cache[i]; sim = float(sims[i])
        row = c.execute("SELECT camera_id, timestamp, label, confidence, bbox, crop_path, frame_path FROM detections WHERE id = ?", (rid,)).fetchone()
        if row:
            camera_id, timestamp, label, confidence, bbox_s, crop_path, frame_path = row
            bbox = bbox_from_str(bbox_s)
            results.append({
                "id": rid,
                "score": sim,
                "camera_id": camera_id,
                "timestamp": timestamp,
                "label": label,
                "confidence": confidence,
                "bbox": bbox,
                "crop_path": crop_path,
                "frame_path": frame_path
            })
    return jsonify(results)

@app.route("/preview/<int:rid>", methods=["GET"])
def preview(rid):
    """
    Return frame image with bbox drawn for detection id
    """
    c = conn.cursor()
    row = c.execute("SELECT frame_path, bbox FROM detections WHERE id = ?", (rid,)).fetchone()
    if not row:
        return jsonify({"error":"id not found"}), 404
    frame_path, bbox_s = row
    frame_path = frame_path.replace("\\", "/")
    bbox = bbox_from_str(bbox_s)
    img = cv2.imread(frame_path)
    if img is None:
        return jsonify({"error":"frame file missing"}), 404
    draw_bbox_on_frame(img, bbox, "match", color=(0,0,255), thickness=2)
    # save temp and send
    tmp = f"preview_{rid}.jpg"
    cv2.imwrite(tmp, img)
    return send_file(tmp, mimetype="image/jpeg")

@app.route("/refresh_index", methods=["POST"])
def refresh():
    refresh_index()
    return jsonify({"status":"ok", "items_indexed": len(ids_cache)})

if __name__ == "__main__":
    print("Starting API on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
