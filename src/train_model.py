"""
train_model.py
--------------
STEP 2 of the pipeline.

Reads every image inside /dataset, extracts the student ID from the filename
(format: name.id.count.jpg), and trains an LBPH (Local Binary Patterns
Histogram) Face Recognizer -- a lightweight, CPU-friendly algorithm well
suited for small/medium datasets and real-time recognition.

Run:
    python src/train_model.py
"""
import argparse
import os
import re
import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from config import DATASET_DIR, TRAINER_FILE, CASCADE_PATH
from utils import log


def get_images_and_labels(path):

    face_samples = []
    ids = []

    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    folder_pattern = re.compile(r'^[sS](\d+)$')

    for entry in os.listdir(path):
        entry_path = os.path.join(path, entry)

        if os.path.isdir(entry_path):
            match = folder_pattern.match(entry)
            if not match:
                continue

            student_id = int(match.group(1))
            image_dir = entry_path
            image_names = os.listdir(image_dir)

        elif os.path.isfile(entry_path):
            image_names = [entry]
            student_id = None
            image_dir = path

        else:
            continue

        for image_name in image_names:
            if not image_name.lower().endswith((".pgm", ".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(image_dir, image_name)

            try:
                pil_img = Image.open(image_path).convert("L")
                img_numpy = np.array(pil_img, "uint8")

                faces = face_detector.detectMultiScale(
                    img_numpy,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(50, 50)
                )

                if len(faces) == 0:
                    continue

                if student_id is None:
                    filename = os.path.basename(image_path)
                    parts = filename.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        student_id = int(parts[1])
                    else:
                        continue

                for (x, y, w, h) in faces:
                    face_samples.append(img_numpy[y:y+h, x:x+w])
                    ids.append(student_id)

            except Exception as e:
                log(f"Skipping {image_path}: {e}")

    return face_samples, ids

def evaluate_model(recognizer, faces, ids, dataset_name="Evaluation"):
    """
    Evaluate LBPH model accuracy for a specified dataset.
    """

    correct = 0
    total = len(faces)

    print(f"\n----------- {dataset_name} Evaluation -----------")

    for i in range(total):
        predicted_id, confidence = recognizer.predict(faces[i])

        print(
            f"Actual ID: {ids[i]} | "
            f"Predicted: {predicted_id} | "
            f"Confidence: {confidence:.2f}"
        )

        # Lower confidence = Better
        if predicted_id == ids[i] and confidence < 100:
            correct += 1

    accuracy = (correct / total) * 100 if total > 0 else 0.0

    print("\n-------------------------------")
    print(f"Correct Predictions : {correct}")
    print(f"Total Images        : {total}")
    print(f"{dataset_name} Accuracy  : {accuracy:.2f}%")
    print("-------------------------------\n")

    return accuracy


def train_model(dataset_path=None, trainer_file=None):

    dataset_dir = dataset_path or DATASET_DIR
    trainer_file = trainer_file or TRAINER_FILE

    if not os.path.exists(dataset_dir):
        log(f"Dataset folder not found: {dataset_dir}")
        return

    if len(os.listdir(dataset_dir)) == 0:
        log(f"Dataset folder is empty: {dataset_dir}")
        return

    log(f"Reading dataset from: {dataset_dir}")

    faces, ids = get_images_and_labels(dataset_dir)

    if len(faces) == 0:
        log("No faces detected.")
        return

    log(f"Total Face Samples : {len(faces)}")
    log(f"Unique Persons     : {len(np.unique(ids))}")

    # Split dataset
    train_faces, test_faces, train_ids, test_ids = train_test_split(
        faces,
        ids,
        test_size=0.20,
        random_state=42,
        stratify=ids,
        shuffle=True
    )

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    log("Training model...")

    recognizer.train(train_faces, np.array(train_ids))

    recognizer.write(trainer_file)

    log(f"Model saved to {trainer_file}")

    # Evaluate both train and test accuracy
    train_accuracy = evaluate_model(recognizer, train_faces, train_ids, "Train")
    test_accuracy = evaluate_model(recognizer, test_faces, test_ids, "Test")

    log("Training completed successfully.")
    log(f"Train Accuracy: {train_accuracy:.2f}% | Test Accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the LBPH face recognizer using a dataset folder."
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_DIR,
        help="Path to the training dataset folder (default: D:\\imagedataset)."
    )
    parser.add_argument(
        "--trainer",
        default=TRAINER_FILE,
        help="Output model file path (default: trainer/trainer.yml)."
    )
    args = parser.parse_args()

    train_model(args.dataset, args.trainer)


