import os, time, argparse
from ultralytics import YOLO
import cv2
import numpy as np
from utils import (ensure_dir, save_crop_and_get_path, draw_bbox_on_frame,
                   init_db, insert_detection, load_clip_model)

from datetime import datetime

def run_ingest(video_source=0, camera_id="cam1", db_path="detections.db",
               out_dir="data", detect_freq=1, target_labels=None, conf_thresh=0.4,
               yolomodel="yolov8n.pt", device=None):
    """
    video_source: 0 or path-to-video or rtsp stream
    detect_freq: run model every detect_freq frames (if using internal model it runs each frame here)
    """
    ensure_dir(out_dir)
    crops_dir = os.path.join(out_dir, "crops")
    frames_dir = os.path.join(out_dir, "frames")
    ensure_dir(crops_dir); ensure_dir(frames_dir)

    # load detection model
    device = device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    print("Using device:", device)
    model = YOLO(yolomodel)  # will auto pick device if YOLO supports; else set in YOLO() call if needed
    # load CLIP
    clip_model = load_clip_model(device=device)

    conn = init_db(db_path)

    #cap = cv2.VideoCapture(int(video_source), cv2.CAP_DSHOW)
    if str(video_source).isdigit():
        cap = cv2.VideoCapture(int(video_source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream ended or cannot read frame")
            break
        frame_idx += 1

        # Run detection every frame (YOLO returns batch results)
        results = model(frame, imgsz=640, conf=conf_thresh)  # adjust imgsz/conf for speed/accuracy

        # results is a list of Result objects. We'll iterate detections
        for res in results:
            boxes = res.boxes  # Boxes object
            for b in boxes:
                conf = float(b.conf[0])
                cls_idx = int(b.cls[0])
                label = model.names[cls_idx]
                if target_labels and label not in target_labels:
                    continue
                x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
                bbox = [x1,y1,x2,y2]

                # save crop & frame thumbnail
                crop_path = save_crop_and_get_path(frame, bbox, crops_dir, prefix=label)
                # save frame snapshot for reference (could be same for many detections; but small cost)
                frame_snapshot_path = os.path.join(frames_dir, f"frame_{frame_idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                cv2.imwrite(frame_snapshot_path, frame)

                # compute CLIP embedding for crop
                # load image with PIL via sentence-transformers pipeline if needed
                from PIL import Image
                img = Image.open(crop_path).convert("RGB")
                emb = clip_model.encode(img, convert_to_numpy=True, normalize_embeddings=True)  # shape (D,)
                emb = emb.astype(np.float32)

                # insert into DB
                timestamp = datetime.now().isoformat(sep=' ', timespec='seconds')
                insert_detection(conn, camera_id, timestamp, label, conf, bbox, crop_path, frame_snapshot_path, emb)

                # option: draw bbox on current frame for visualization
                draw_bbox_on_frame(frame, bbox, f"{label} {conf:.2f}")
        # show window optionally (for local debug)
        cv2.imshow(f"Ingest-{camera_id}", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="camera index or path or rtsp url")
    parser.add_argument("--camera-id", default="cam1")
    parser.add_argument("--db", default="detections.db")
    parser.add_argument("--out", default="data")
    parser.add_argument("--yolo", default="yolov8n.pt")
    parser.add_argument("--labels", nargs="*", help="only index these labels (e.g., bottle)")
    args = parser.parse_args()
    run_ingest(video_source=args.source,
               camera_id=args.camera_id,
               db_path=args.db,
               out_dir=args.out,
               target_labels=args.labels,
               yolomodel=args.yolo)
