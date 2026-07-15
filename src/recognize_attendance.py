"""
recognize_attendance.py
-----------------------
STEP 3 of the pipeline.

Opens the webcam, detects & recognizes faces in real time using the
trained LBPH model, and automatically marks attendance in a daily CSV
file (attendance/Attendance_YYYY-MM-DD.csv), avoiding duplicate entries
within MIN_MINUTES_BETWEEN_MARKS.

Run:
    python src/recognize_attendance.py
"""

import os
import csv
import cv2
from datetime import datetime, timedelta

from config import (
    TRAINER_FILE, CASCADE_PATH, ATTENDANCE_DIR,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    CONFIDENCE_THRESHOLD, MIN_MINUTES_BETWEEN_MARKS
)
from utils import log, load_student_map


def get_today_file():
    today_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(ATTENDANCE_DIR, f"Attendance_{today_str}.csv")


def load_already_marked(filepath):
    """Returns {name: last_marked_datetime} for today's file, if it exists."""
    marked = {}
    if not os.path.exists(filepath):
        return marked

    with open(filepath, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                marked[row["Name"]] = datetime.strptime(
                    f'{row["Date"]} {row["Time"]}', "%Y-%m-%d %H:%M:%S"
                )
            except Exception:
                continue
    return marked


def mark_attendance(name, marked_cache):
    filepath = get_today_file()
    now = datetime.now()

    last_marked = marked_cache.get(name)
    if last_marked and (now - last_marked) < timedelta(minutes=MIN_MINUTES_BETWEEN_MARKS):
        return False  # too soon, skip duplicate

    file_exists = os.path.exists(filepath)
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Date", "Time"])
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

    marked_cache[name] = now
    log(f"Attendance marked: {name} at {now.strftime('%H:%M:%S')}")
    return True


def run_recognition():
    if not os.path.exists(TRAINER_FILE):
        log("No trained model found. Run capture_faces.py then train_model.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    student_map = load_student_map()

    if not student_map:
        log("student_data.csv is empty. Register at least one student first.")
        return

    cam = cv2.VideoCapture(CAMERA_INDEX)
    cam.set(3, FRAME_WIDTH)
    cam.set(4, FRAME_HEIGHT)

    if not cam.isOpened():
        raise RuntimeError("Could not access the webcam. Check CAMERA_INDEX in config.py.")

    marked_cache = load_already_marked(get_today_file())
    font = cv2.FONT_HERSHEY_SIMPLEX

    log("Attendance session started. Press 'q' to quit.")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                                minSize=(60, 60))

        for (x, y, w, h) in faces:
            student_id, confidence = recognizer.predict(gray[y:y + h, x:x + w])
            # NOTE: In LBPH, LOWER confidence value = better match
            if confidence < CONFIDENCE_THRESHOLD:
                name = student_map.get(student_id, "Unknown")
                mark_attendance(name, marked_cache)
                label = f"{name} ({round(100 - confidence)}%)"
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x + 5, y - 10), font, 0.8, color, 2)

        cv2.imshow("Smart Attendance - press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    log(f"Session ended. Attendance saved to: {get_today_file()}")


if __name__ == "__main__":
    run_recognition()
