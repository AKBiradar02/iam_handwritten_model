import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import logging
import os
from PIL import Image, ImageTk
import cv2
import fitz  # PyMuPDF
import io
from demo.InferenceModellll import ImageToWordModel
from mltu.configs import BaseModelConfigs

# Load trained model
MODEL_PATH = "C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502240957\\model.h5"
CONFIGS_PATH = "C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502240957\\configs.yaml"

configs = BaseModelConfigs.load(CONFIGS_PATH)
char_list = configs.vocab
ocr_model = ImageToWordModel(MODEL_PATH, char_list)

class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OCR Text Extractor with ML")
        self.root.geometry("1000x800")

        self.file_path = ""
        self.setup_ui()

    def setup_ui(self):
        self.main_container = ttk.Frame(self.root, padding="10")
        self.main_container.pack(fill=tk.BOTH, expand=True)
        self.setup_file_section()
        self.setup_preview_section()
        self.setup_options_section()
        self.setup_output_section()

    def setup_file_section(self):
        file_frame = ttk.LabelFrame(self.main_container, text="File Selection", padding="5")
        file_frame.grid(row=0, column=0, sticky="ew", pady=5)

        self.file_label = ttk.Label(file_frame, text="No file selected")
        self.file_label.pack(pady=5)

        self.select_button = ttk.Button(file_frame, text="Select File", command=self.select_file)
        self.select_button.pack(pady=5)

    def setup_preview_section(self):
        preview_frame = ttk.LabelFrame(self.main_container, text="Image Preview", padding="5")
        preview_frame.grid(row=1, column=0, sticky="nsew", pady=5)

        self.preview_label = tk.Label(preview_frame, width=50, height=20, anchor="center")
        self.preview_label.pack(pady=5)

    def setup_options_section(self):
        options_frame = ttk.LabelFrame(self.main_container, text="Processing Options", padding="5")
        options_frame.grid(row=2, column=0, sticky="ew", pady=5)

        self.process_button = ttk.Button(options_frame, text="Extract Text", command=self.process_image)
        self.process_button.pack(pady=10)

    def setup_output_section(self):
        output_frame = ttk.LabelFrame(self.main_container, text="Extracted Text", padding="5")
        output_frame.grid(row=3, column=0, sticky="ew", pady=5)

        text_container = ttk.Frame(output_frame)
        text_container.pack(fill=tk.BOTH, pady=5)

        self.text_widget = tk.Text(text_container, wrap=tk.WORD, height=10)
        scrollbar = ttk.Scrollbar(text_container, orient=tk.VERTICAL, command=self.text_widget.yview)
        self.text_widget.configure(yscrollcommand=scrollbar.set)

        self.text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def select_file(self):
        self.file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg"), ("PDF Files", "*.pdf")])
        if self.file_path:
            self.file_label.config(text=f"Selected: {os.path.basename(self.file_path)}")
            self.update_preview()

    def update_preview(self):
        try:
            img = Image.open(self.file_path)
            img.thumbnail((400, 400))
            photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=photo)
            self.preview_label.image = photo
        except Exception:
            self.preview_label.config(text="PDF selected")

    def process_image(self):
        if not self.file_path:
            messagebox.showwarning("Warning", "Please select a file first.")
            return

        try:
            self.text_widget.delete("1.0", tk.END)
            self.text_widget.insert(tk.END, "Processing... Please wait.\n\n")
            self.root.update()

            if self.file_path.lower().endswith(".pdf"):
                text = self.extract_text_from_pdf(self.file_path)
            else:
                img = cv2.imread(self.file_path)
                if img is None:
                    raise ValueError("Invalid image file.")
                
                text = ocr_model.predict(img)
                print(text)

                if not text:
                    text = "No text detected"

            self.text_widget.delete("1.0", tk.END)
            self.text_widget.insert(tk.END, text)
            self.root.update_idletasks()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def extract_text_from_pdf(self, pdf_path):
        doc = fitz.open(pdf_path)
        page = doc.load_page(0)
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        img = np.array(img)
        return ocr_model.predict(img)

if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()
