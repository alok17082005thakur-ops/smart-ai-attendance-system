"""
config.py
----------
Central configuration for the AI-Based Smart Attendance Monitoring System.
Keeping paths and constants here means every other module stays clean
and you only need to change settings in ONE place.
"""

import os

# ---------- Base Paths ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = r"D:\imagedataset"  # user-provided dataset folder
# If you prefer the repository-local dataset folder, uncomment:
# DATASET_DIR = os.path.join(BASE_DIR, "dataset")          # stores captured face images
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")           # stores trained model (.yml)
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")     # stores daily attendance CSVs
STUDENT_DATA_FILE = os.path.join(BASE_DIR, "student_data.csv")  # student ID -> Name map

TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")

# ---------- OpenCV Haar Cascade ----------
import cv2
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ---------- Camera ----------
CAMERA_INDEX = 0            # 0 = default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------- Face Capture ----------
SAMPLES_PER_USER = 60        # number of face images captured per registration
CAPTURE_DELAY_MS = 100       # delay between capturing frames (throttling)

# ---------- Recognition ----------
CONFIDENCE_THRESHOLD = 65     # LBPH: LOWER value = more confident match (0 = perfect match)
                              # Anything above this threshold is treated as "Unknown"

# ---------- Attendance Rules ----------
MIN_MINUTES_BETWEEN_MARKS = 5   # prevents duplicate attendance entries for the same person/day

# Ensure required folders exist
for folder in (DATASET_DIR, TRAINER_DIR, ATTENDANCE_DIR):
    os.makedirs(folder, exist_ok=True)
