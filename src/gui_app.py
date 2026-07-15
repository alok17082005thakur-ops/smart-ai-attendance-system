"""
gui_app.py
----------
A simple Tkinter desktop GUI that ties the whole pipeline together, so
end-users don't need to run scripts manually from the terminal.

Buttons:
    1. Register New Student  -> capture_faces.py
    2. Train Model           -> train_model.py
    3. Start Attendance      -> recognize_attendance.py
    4. View Today's Attendance

Run:
    python src/gui_app.py
"""

import os
import csv
import tkinter as tk
from tkinter import messagebox, ttk, simpledialog
from datetime import datetime

import capture_faces
import train_model
import recognize_attendance
from config import ATTENDANCE_DIR
from utils import get_next_student_id, add_student_to_map, log


class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI-Based Smart Attendance Monitoring System")
        self.root.geometry("480x420")
        self.root.resizable(False, False)

        title = tk.Label(root, text="Smart Attendance System",
                          font=("Segoe UI", 18, "bold"), pady=20)
        title.pack()

        subtitle = tk.Label(root, text="Face Recognition Based Attendance",
                             font=("Segoe UI", 10), fg="gray")
        subtitle.pack(pady=(0, 20))

        btn_style = {"font": ("Segoe UI", 11), "width": 30, "height": 2}

        tk.Button(root, text="1. Register New Student", command=self.register_student,
                  bg="#4CAF50", fg="white", **btn_style).pack(pady=6)

        tk.Button(root, text="2. Train Recognition Model", command=self.train,
                  bg="#2196F3", fg="white", **btn_style).pack(pady=6)

        tk.Button(root, text="3. Start Attendance (Camera)", command=self.start_attendance,
                  bg="#FF9800", fg="white", **btn_style).pack(pady=6)

        tk.Button(root, text="4. View Today's Attendance", command=self.view_attendance,
                  bg="#9C27B0", fg="white", **btn_style).pack(pady=6)

        self.status = tk.Label(root, text="Ready.", fg="gray", font=("Segoe UI", 9))
        self.status.pack(side="bottom", pady=10)

    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()

    # ---------------- Button Actions ----------------

    def register_student(self):
        name = simpledialog.askstring("Register Student", "Enter student's full name:")
        if not name:
            return

        student_id = get_next_student_id()
        self.set_status(f"Opening camera to register '{name}'... Press 'q' in the camera window to cancel.")

        try:
            capture_faces.capture_faces_gui(name, student_id)
            add_student_to_map(student_id, name)
            messagebox.showinfo("Success", f"Registered '{name}' (ID: {student_id}) successfully.")
            self.set_status(f"Registered '{name}' (ID: {student_id}).")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.set_status("Error during registration.")

    def train(self):
        self.set_status("Training model... please wait.")
        try:
            train_model.train_model()
            messagebox.showinfo("Success", "Model trained successfully.")
            self.set_status("Model trained successfully.")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.set_status("Error during training.")

    def start_attendance(self):
        self.set_status("Starting camera for attendance... Press 'q' in the camera window to stop.")
        try:
            recognize_attendance.run_recognition()
            self.set_status("Attendance session ended.")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.set_status("Error during attendance session.")

    def view_attendance(self):
        today_str = datetime.now().strftime("%Y-%m-%d")
        filepath = os.path.join(ATTENDANCE_DIR, f"Attendance_{today_str}.csv")

        if not os.path.exists(filepath):
            messagebox.showinfo("No Data", "No attendance has been recorded today yet.")
            return

        popup = tk.Toplevel(self.root)
        popup.title(f"Attendance - {today_str}")
        popup.geometry("400x300")

        tree = ttk.Treeview(popup, columns=("Name", "Date", "Time"), show="headings")
        for col in ("Name", "Date", "Time"):
            tree.heading(col, text=col)
        tree.pack(fill="both", expand=True)

        with open(filepath, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tree.insert("", "end", values=(row["Name"], row["Date"], row["Time"]))


if __name__ == "__main__":
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()
