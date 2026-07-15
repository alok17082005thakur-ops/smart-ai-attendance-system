"""
capture_faces.py
----------------
STEP 1 of the pipeline.

Registers a new person into the system by:
1. Asking for their Name (ID is auto-generated).
2. Opening the webcam and capturing multiple grayscale face crops.
3. Saving them to /dataset as  <name>.<id>.<count>.jpg
4. Recording the id->name mapping in student_data.csv

Run:
    python src/capture_faces.py
"""

import cv2
import sys

from config import (
    DATASET_DIR, CASCADE_PATH, CAMERA_INDEX,
    FRAME_WIDTH, FRAME_HEIGHT, SAMPLES_PER_USER
)
from utils import log, add_student_to_map, get_next_student_id


def capture_faces_gui(name: str, student_id: int):
    """
    Same capture logic as capture_faces(), but takes name/id as arguments
    instead of reading from the terminal. Used by gui_app.py.
    Does NOT write to student_data.csv itself -- the caller does that,
    so the GUI can control the flow/messages.
    """
    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    if face_detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade from {CASCADE_PATH}")

    cam = cv2.VideoCapture(CAMERA_INDEX)
    cam.set(3, FRAME_WIDTH)
    cam.set(4, FRAME_HEIGHT)

    if not cam.isOpened():
        raise RuntimeError(
            "Could not access the webcam. Check CAMERA_INDEX in config.py "
            "or make sure no other app is using the camera."
        )

    log(f"Registering '{name}' with ID {student_id}. Look at the camera...")
    count = 0
    while True:
        ok, frame = cam.read()
        if not ok:
            log("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            count += 1
            face_crop = gray[y:y + h, x:x + w]
            filepath = f"{DATASET_DIR}/{name}.{student_id}.{count}.jpg"
            cv2.imwrite(filepath, face_crop)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {count}/{SAMPLES_PER_USER}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Registering Face - press 'q' to cancel", frame)

        if cv2.waitKey(100) & 0xFF == ord('q'):
            log("Registration cancelled by user.")
            break

        if count >= SAMPLES_PER_USER:
            break

    cam.release()
    cv2.destroyAllWindows()
    log(f"Captured {count} face samples for '{name}' (ID: {student_id}).")
    if count == 0:
        raise RuntimeError("No face samples were captured. Try again with better lighting.")


def capture_faces():
    name = input("Enter the person's full name: ").strip()
    if not name:
        print("Name cannot be empty. Aborting.")
        sys.exit(1)

    student_id = get_next_student_id()

    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    if face_detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade from {CASCADE_PATH}")

    cam = cv2.VideoCapture(CAMERA_INDEX)
    cam.set(3, FRAME_WIDTH)
    cam.set(4, FRAME_HEIGHT)

    if not cam.isOpened():
        raise RuntimeError(
            "Could not access the webcam. Check CAMERA_INDEX in config.py "
            "or make sure no other app is using the camera."
        )

    log(f"Registering '{name}' with ID {student_id}. Look at the camera...")

    count = 0
    while True:
        ok, frame = cam.read()
        if not ok:
            log("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            count += 1
            face_crop = gray[y:y + h, x:x + w]
            filepath = f"{DATASET_DIR}/{name}.{student_id}.{count}.jpg"
            cv2.imwrite(filepath, face_crop)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {count}/{SAMPLES_PER_USER}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Registering Face - press 'q' to cancel", frame)

        if cv2.waitKey(100) & 0xFF == ord('q'):
            log("Registration cancelled by user.")
            cam.release()
            cv2.destroyAllWindows()
            return

        if count >= SAMPLES_PER_USER:
            break

    cam.release()
    cv2.destroyAllWindows()

    add_student_to_map(student_id, name)
    log(f"Done. Captured {count} face samples for '{name}' (ID: {student_id}).")
    log("Next step: run 'python src/train_model.py' to train the recognizer.")


if __name__ == "__main__":
    capture_faces()
