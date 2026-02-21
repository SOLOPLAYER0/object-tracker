# 🧠 AI Smart Object Search System

Turn your room into a searchable visual memory using AI.

This project is a real-time AI-powered object search system that detects, stores, and retrieves objects from live camera feeds using natural language or image queries.

It combines YOLOv8 for real-time object detection and CLIP (Contrastive Language–Image Pretraining) for semantic embedding and retrieval. Detected objects are stored in a local SQLite database along with visual embeddings, enabling efficient cosine similarity-based search.

## 🚀 Features

- 🔍 Text-based object search (e.g., "cell phone", "blue bottle")
- 🖼 Image-based reverse search
- 📸 Bounding-box preview of detected objects
- 📡 Multi-source video ingestion:
    - Webcam
    - USB cameras
    - IP camera (HTTP/RTSP)

- ⚡ Real-time detection with GPU acceleration (CUDA)
- 💾 Local storage using SQLite
- 🌐 Simple HTML-based web interface

## 🏗️ System Architecture
```bash
Camera (Webcam / IP Stream)
        ↓
    ingest.py
(YOLO Detection + CLIP Embedding)
        ↓
SQLite Database (detections.db)
        ↓
      api.py
 (Search + Retrieval API)
        ↓
   HTML Frontend (ui.html)
```

## ⚙️ Tech Stack

- Python
- YOLOv8 (Ultralytics)
- CLIP (Sentence-Transformers)
- PyTorch (CUDA)
- OpenCV
- Flask (REST API)
- SQLite
- HTML / CSS / JavaScript

## 📂 Project Structure
```bash
object-search-system/
│
├── api.py               # Flask API (search & preview)
├── ingest.py            # Real-time ingestion pipeline
├── utils.py             # Helper functions
├── ui.html              # Simple frontend UI
├── requirements.txt     # Project dependencies
├── .gitignore
└── README.md
```

Note: Generated files like data/, detections.db, and model weights are excluded from version control.

## 🧠 How It Works
### 1️⃣ Ingestion (ingest.py)

- Captures frames from camera
- Runs YOLOv8 object detection
- Extracts object crops
- Generates CLIP embeddings
- Stores metadata + embeddings in SQLite

### 2️⃣ Search API (api.py)

Supports:

🔹 Text Search
```bash
POST /search/text
```
Returns top-k similar objects using cosine similarity.

🔹 Image Search
```bash
POST /search/image
```
Find visually similar objects from stored detections.

🔹 Preview
```bash
GET /preview/<id>
```
Returns the frame with bounding box drawn.

## 🛠️ Installation

### 1️⃣ Clone Repository
```bash
git clone https://github.com/yourusername/object-search-system.git
cd object-search-system
```

### 2️⃣ Create Environment (Recommended)
```bash
conda create -n objtrack python=3.11
conda activate objtrack
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
## ▶️ Usage

## Start Ingestion
Using webcam:
```bash
python ingest.py --source 0 --camera-id room
```
Using IP camera:
```bash
python ingest.py --source "http://<ip>:8080/video" --camera-id room
```
## Start API
```bash
python api.py
```
Open in browser:
```bash
http://localhost:5000/ui
```

### 📈 Experimental Results

- Real-time detection: ~25–40 FPS (GPU)
- Fast semantic retrieval (<30ms per query)
- Accurate zero-shot text matching using CLIP
- Supports multi-camera input

### 🔮 Future Improvements

- FAISS-based vector database for large-scale indexing
- Mobile app interface
- Multi-camera synchronization
- Alert/notification system
- Object re-identification for tracking instances

## 👨‍💻 Author

Shashank Pratyush
AI / ML Enthusiast