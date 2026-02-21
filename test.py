import sqlite3

conn = sqlite3.connect("detections.db")
rows = conn.execute("SELECT id, label, timestamp FROM detections LIMIT 5").fetchall()
print(rows)
