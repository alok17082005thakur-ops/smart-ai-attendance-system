# AI-Based Smart Attendance Monitoring System

A real-time, face-recognition based attendance system built with **Python + OpenCV**.
No internet, cloud API, or paid service required — everything runs locally using your webcam.

---

## How It Works (Pipeline)

```
1. Register Student  ->  2. Train Model  ->  3. Run Attendance
   (capture_faces.py)      (train_model.py)    (recognize_attendance.py)
```

1. **Register**: Capture ~60 grayscale face images per student via webcam (Haar Cascade face detection).
2. **Train**: An **LBPH (Local Binary Patterns Histogram)** face recognizer is trained on all captured faces.
   LBPH is lightweight, CPU-friendly, and works well even with a small number of samples — ideal for a
   college project (no GPU needed).
3. **Recognize & Mark Attendance**: The webcam feed is scanned frame-by-frame. Recognized faces are
   automatically logged into a daily CSV file (`attendance/Attendance_YYYY-MM-DD.csv`) with Name, Date,
   and Time — with duplicate-prevention (won't re-mark the same person within 5 minutes).

---

## Project Structure

```
AI_Smart_Attendance_System/
|
├── src/
│   ├── config.py                 # All settings (paths, thresholds, camera index)
│   ├── utils.py                  # Student database helpers (CSV based)
│   ├── capture_faces.py          # Step 1: Register a new student (CLI)
│   ├── train_model.py            # Step 2: Train the LBPH recognizer
│   ├── recognize_attendance.py   # Step 3: Live recognition + attendance marking
│   └── gui_app.py                # Optional: Tkinter desktop GUI wrapping all 3 steps
│
├── dataset/           # Captured face images get stored here (auto-created)
├── trainer/           # trainer.yml (trained model) gets saved here
├── attendance/        # Daily attendance CSV files get saved here
├── student_data.csv   # Auto-generated: maps Student ID -> Name
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.9+, a working webcam.

---

## Usage

### Option A — Command Line (step by step)

```bash
cd src

# Step 1: Register each student (run once per person)
python capture_faces.py

# Step 2: Train the model (run after registering all students, or whenever new students are added)
python train_model.py

# Step 3: Start live attendance
python recognize_attendance.py
```

Press **`q`** in any camera window to stop/cancel that step.

### Option B — Desktop GUI (recommended for demos/viva)

```bash
cd src
python gui_app.py
```

This opens a simple window with 4 buttons:
1. **Register New Student** — prompts for name, opens camera to capture face samples.
2. **Train Recognition Model** — retrains the model on all registered students.
3. **Start Attendance (Camera)** — opens live recognition; marks attendance automatically.
4. **View Today's Attendance** — shows today's attendance log in a table.

---

## Configuration (`src/config.py`)

| Setting | Description | Default |
|---|---|---|
| `CAMERA_INDEX` | Which webcam to use | `0` |
| `SAMPLES_PER_USER` | Face images captured per registration | `60` |
| `CONFIDENCE_THRESHOLD` | LBPH match threshold (lower = stricter). Faces above this are "Unknown" | `65` |
| `MIN_MINUTES_BETWEEN_MARKS` | Prevents duplicate attendance marks for the same person/day | `5` |

Tune `CONFIDENCE_THRESHOLD` if you get too many "Unknown" results (increase it) or false-positive matches
(decrease it).

---

## Notes for Your Capstone Report

- **Face Detection**: Haar Cascade Classifier (`haarcascade_frontalface_default.xml`, bundled with OpenCV).
- **Face Recognition**: LBPH (Local Binary Patterns Histogram) — chosen over deep-learning embeddings
  (e.g. FaceNet/dlib) for simplicity, offline operation, and low hardware requirements, at the cost of
  lower accuracy on large datasets or challenging lighting/pose variation.
- **Possible Extensions** (good "future scope" section for a report):
  - Swap LBPH for a deep embedding model (e.g. `face_recognition`/dlib or a small CNN) for higher accuracy.
  - Add liveness detection (blink/eye-motion check) to prevent spoofing via photos.
  - Push attendance records to a proper database (SQLite/MySQL) or a Google Sheet via API instead of CSV.
  - Add an admin dashboard (e.g. Streamlit) for attendance analytics and student management.
  - Deploy on Raspberry Pi with a dedicated camera module for classroom installation.

---

## Troubleshooting

- **"Could not access the webcam"** → Close other apps using the camera, or change `CAMERA_INDEX` in
  `config.py` (try `1`, `2`, etc.).
- **Too many "Unknown" labels** → Retrain with more/better-lit face samples, or raise `CONFIDENCE_THRESHOLD`.
- **`cv2.face` not found** → Make sure you installed `opencv-contrib-python`, not plain `opencv-python`
  (the contrib package includes the `face` module).
