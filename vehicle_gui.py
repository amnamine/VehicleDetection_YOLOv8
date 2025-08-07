import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import numpy as np
import os
from tkinter import ttk

class VehicleDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Vehicle Detection with YOLOv8")
        self.root.geometry("900x700")
        self.root.configure(bg="#2C3E50")

        # Set window icon
        icon_path = "car_icon.ico"
        if os.path.exists(icon_path):
            self.root.iconbitmap(icon_path)

        # Load YOLO model
        self.model = YOLO('vehicleL.pt')
        
        # Initialize variables
        self.current_image = None
        self.photo = None
        
        # Apply modern style
        self.style = ttk.Style()
        self.style.configure('Custom.TButton', font=('Arial', 12))
        
        self.create_widgets()
    
    def create_widgets(self):
        # Create main container with padding
        main_container = tk.Frame(self.root, bg="#2C3E50", padx=20, pady=20)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Create header with icon and text
        header_frame = tk.Frame(main_container, bg="#2C3E50")
        header_frame.pack(fill=tk.X, pady=(0, 20))

        title_text = tk.Label(header_frame, 
                            text="Vehicle Detection System",
                            font=("Helvetica", 28, "bold"),
                            fg="#ECF0F1",
                            bg="#2C3E50")
        title_text.pack()

        subtitle_text = tk.Label(header_frame,
                               text="Powered by YOLOv8",
                               font=("Helvetica", 14),
                               fg="#BDC3C7",
                               bg="#2C3E50")
        subtitle_text.pack()

        # Create buttons frame with modern styling
        btn_frame = tk.Frame(main_container, bg="#2C3E50")
        btn_frame.pack(pady=20)

        button_configs = [
            ("Load Image", "#27AE60", self.load_image),
            ("Predict", "#2980B9", self.predict),
            ("Reset", "#C0392B", self.reset)
        ]

        for text, color, command in button_configs:
            btn = tk.Button(btn_frame, text=text,
                          command=command,
                          width=15,
                          font=("Helvetica", 12, "bold"),
                          bg=color,
                          fg="white",
                          relief=tk.FLAT,
                          cursor="hand2")
            btn.pack(side=tk.LEFT, padx=10)
            # Add hover effect
            btn.bind('<Enter>', lambda e, b=btn: b.configure(bg=self.adjust_color(b.cget('bg'), 1.1)))
            btn.bind('<Leave>', lambda e, b=btn, c=color: b.configure(bg=c))

        # Create image display area with border
        self.image_frame = tk.Frame(main_container,
                                  bg="#34495E",
                                  bd=2,
                                  relief=tk.GROOVE,
                                  width=800,
                                  height=450)
        self.image_frame.pack(pady=20)
        self.image_frame.pack_propagate(0)

        self.image_label = tk.Label(self.image_frame, bg="#34495E")
        self.image_label.pack(expand=True)

        # Create status bar with modern look
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        self.status_bar = tk.Label(main_container,
                                 textvariable=self.status_var,
                                 font=("Helvetica", 10),
                                 bg="#34495E",
                                 fg="#ECF0F1",
                                 pady=5,
                                 bd=1,
                                 relief=tk.FLAT)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def adjust_color(self, color, factor):
        # Helper function to adjust color brightness for hover effect
        r, g, b = self.root.winfo_rgb(color)
        r = min(int((r/256) * factor), 255)
        g = min(int((g/256) * factor), 255)
        b = min(int((b/256) * factor), 255)
        return f"#{r:02x}{g:02x}{b:02x}"

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff")])
        if file_path:
            try:
                self.current_image = cv2.imread(file_path)
                self.display_image(self.current_image)
                self.status_var.set("Image loaded successfully")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")

    def display_image(self, image):
        if image is not None:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            aspect_ratio = image.shape[1] / image.shape[0]
            target_height = 400
            target_width = int(target_height * aspect_ratio)
            
            if target_width > 800:
                target_width = 800
                target_height = int(target_width / aspect_ratio)

            image_resized = cv2.resize(image_rgb, (target_width, target_height))
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(image_resized))
            self.image_label.config(image=self.photo)

    def predict(self):
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        try:
            results = self.model.predict(self.current_image)[0]
            annotated_image = results.plot()
            self.display_image(annotated_image)
            self.status_var.set(f"Detected {len(results.boxes)} vehicles")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")

    def reset(self):
        self.image_label.config(image="")
        self.current_image = None
        self.photo = None
        self.status_var.set("Ready")

if __name__ == "__main__":
    root = tk.Tk()
    app = VehicleDetectorGUI(root)
    root.mainloop()
