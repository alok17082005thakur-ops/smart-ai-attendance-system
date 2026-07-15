"""
utils.py
--------
Helper functions shared across the project:
- Student ID <-> Name database (CSV based, no SQL server needed)
- Simple logging helper
"""

import csv
import os
from datetime import datetime

from config import STUDENT_DATA_FILE


def log(msg: str):
    """Timestamped console logging for easy debugging."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def load_student_map() -> dict:
    """
    Loads student_id -> name mapping from student_data.csv.
    Returns an empty dict if the file doesn't exist yet.
    """
    student_map = {}
    if not os.path.exists(STUDENT_DATA_FILE):
        return student_map

    with open(STUDENT_DATA_FILE, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            student_map[int(row["id"])] = row["name"]
    return student_map


def add_student_to_map(student_id: int, name: str):
    """
    Appends a new student_id -> name entry to student_data.csv.
    Creates the file with headers if it doesn't already exist.
    """
    file_exists = os.path.exists(STUDENT_DATA_FILE)

    with open(STUDENT_DATA_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["id", "name"])
        writer.writerow([student_id, name])


def get_next_student_id() -> int:
    """Auto-generates the next available student ID (starts from 1)."""
    student_map = load_student_map()
    if not student_map:
        return 1
    return max(student_map.keys()) + 1
