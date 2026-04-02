#!/usr/bin/env python3
"""Depth Anything V2 - Desktop GUI Application"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import matplotlib
import matplotlib.cm as cm

# Add repo to path
REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Depth-Anything-V2")
sys.path.insert(0, REPO_DIR)

import torch
from depth_anything_v2.dpt import DepthAnythingV2

MODEL_CONFIGS = {
    'Small (vits)': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'Base (vitb)':  {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'Large (vitl)': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

COLORMAPS = ['Spectral_r', 'inferno', 'magma', 'viridis', 'plasma', 'turbo', 'gray']

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


class DepthGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Depth Anything V2")
        self.root.geometry("1400x800")
        self.root.minsize(900, 600)

        self.model = None
        self.current_model_name = None
        self.original_image = None  # BGR numpy array for model
        self.original_pil = None    # PIL RGB for display
        self.depth_raw = None       # Raw depth output
        self.depth_colored = None   # Colored depth PIL image

        self._build_ui()

    def _build_ui(self):
        # --- Top toolbar ---
        toolbar = ttk.Frame(self.root, padding=5)
        toolbar.pack(fill=tk.X, side=tk.TOP)

        ttk.Button(toolbar, text="Open Image", command=self.open_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Open Folder", command=self.open_folder).pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(toolbar, text="Model:").pack(side=tk.LEFT, padx=2)
        self.model_var = tk.StringVar(value="Small (vits)")
        model_combo = ttk.Combobox(toolbar, textvariable=self.model_var,
                                   values=list(MODEL_CONFIGS.keys()), state='readonly', width=14)
        model_combo.pack(side=tk.LEFT, padx=2)

        ttk.Label(toolbar, text="Colormap:").pack(side=tk.LEFT, padx=(12, 2))
        self.cmap_var = tk.StringVar(value="Spectral_r")
        cmap_combo = ttk.Combobox(toolbar, textvariable=self.cmap_var,
                                  values=COLORMAPS, state='readonly', width=12)
        cmap_combo.pack(side=tk.LEFT, padx=2)
        cmap_combo.bind("<<ComboboxSelected>>", lambda e: self._recolor_depth())

        ttk.Label(toolbar, text="Input Size:").pack(side=tk.LEFT, padx=(12, 2))
        self.input_size_var = tk.IntVar(value=518)
        size_spin = ttk.Spinbox(toolbar, from_=256, to=1024, increment=14,
                                textvariable=self.input_size_var, width=6)
        size_spin.pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self.run_btn = ttk.Button(toolbar, text="Generate Depth Map", command=self.run_inference)
        self.run_btn.pack(side=tk.LEFT, padx=4)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Button(toolbar, text="Save Depth", command=self.save_depth).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Save All", command=self.save_all).pack(side=tk.LEFT, padx=2)

        self.device_label = ttk.Label(toolbar, text=f"Device: {DEVICE.upper()}", foreground="gray")
        self.device_label.pack(side=tk.RIGHT, padx=8)

        # --- Status bar ---
        status_frame = ttk.Frame(self.root, padding=2)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_var = tk.StringVar(value="Ready. Open an image to get started.")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate', length=150)
        self.progress.pack(side=tk.RIGHT, padx=4)

        # --- Main display area ---
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left panel: file list (for folder mode)
        self.file_list_frame = ttk.LabelFrame(main_frame, text="Images", width=200)
        self.file_list_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        self.file_list_frame.pack_propagate(False)

        self.file_listbox = tk.Listbox(self.file_list_frame, width=25)
        file_scroll = ttk.Scrollbar(self.file_list_frame, orient=tk.VERTICAL, command=self.file_listbox.yview)
        self.file_listbox.configure(yscrollcommand=file_scroll.set)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        file_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.bind("<<ListboxSelect>>", self._on_file_select)
        self.image_files = []

        # Center: image display
        display_frame = ttk.Frame(main_frame)
        display_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Original image
        left_label_frame = ttk.LabelFrame(display_frame, text="Original")
        left_label_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))
        self.original_canvas = tk.Canvas(left_label_frame, bg="#2b2b2b")
        self.original_canvas.pack(fill=tk.BOTH, expand=True)

        # Depth map
        right_label_frame = ttk.LabelFrame(display_frame, text="Depth Map")
        right_label_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0))
        self.depth_canvas = tk.Canvas(right_label_frame, bg="#2b2b2b")
        self.depth_canvas.pack(fill=tk.BOTH, expand=True)

        # Bind resize
        self.original_canvas.bind("<Configure>", lambda e: self._display_images())
        self.depth_canvas.bind("<Configure>", lambda e: self._display_images())

    def _set_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("All files", "*.*")]
        )
        if path:
            self._load_image(path)

    def open_folder(self):
        folder = filedialog.askdirectory(title="Select Folder with Images")
        if not folder:
            return
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
        self.image_files = sorted([
            os.path.join(folder, f) for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in exts
        ])
        self.file_listbox.delete(0, tk.END)
        for f in self.image_files:
            self.file_listbox.insert(tk.END, os.path.basename(f))
        if self.image_files:
            self.file_listbox.selection_set(0)
            self._load_image(self.image_files[0])
        self._set_status(f"Loaded folder with {len(self.image_files)} images.")

    def _on_file_select(self, event):
        sel = self.file_listbox.curselection()
        if sel:
            self._load_image(self.image_files[sel[0]])

    def _load_image(self, path):
        self.original_image = cv2.imread(path)
        if self.original_image is None:
            messagebox.showerror("Error", f"Could not load image:\n{path}")
            return
        rgb = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        self.original_pil = Image.fromarray(rgb)
        self.depth_raw = None
        self.depth_colored = None
        self.current_image_path = path
        self._display_images()
        h, w = self.original_image.shape[:2]
        self._set_status(f"Loaded: {os.path.basename(path)} ({w}x{h})")

    def _fit_image_to_canvas(self, pil_img, canvas):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 10 or ch < 10:
            return None
        iw, ih = pil_img.size
        scale = min(cw / iw, ch / ih, 1.0)
        new_w = max(int(iw * scale), 1)
        new_h = max(int(ih * scale), 1)
        return pil_img.resize((new_w, new_h), Image.LANCZOS)

    def _display_images(self):
        # Original
        self.original_canvas.delete("all")
        if self.original_pil:
            resized = self._fit_image_to_canvas(self.original_pil, self.original_canvas)
            if resized:
                self._orig_tk = ImageTk.PhotoImage(resized)
                cw = self.original_canvas.winfo_width()
                ch = self.original_canvas.winfo_height()
                self.original_canvas.create_image(cw // 2, ch // 2, image=self._orig_tk)

        # Depth
        self.depth_canvas.delete("all")
        if self.depth_colored:
            resized = self._fit_image_to_canvas(self.depth_colored, self.depth_canvas)
            if resized:
                self._depth_tk = ImageTk.PhotoImage(resized)
                cw = self.depth_canvas.winfo_width()
                ch = self.depth_canvas.winfo_height()
                self.depth_canvas.create_image(cw // 2, ch // 2, image=self._depth_tk)

    def _load_model(self, model_name):
        if self.current_model_name == model_name and self.model is not None:
            return True

        config = MODEL_CONFIGS[model_name]
        encoder = config['encoder']
        ckpt_path = os.path.join(REPO_DIR, 'checkpoints', f'depth_anything_v2_{encoder}.pth')

        if not os.path.exists(ckpt_path):
            messagebox.showerror("Missing Model",
                f"Model weights not found:\n{ckpt_path}\n\n"
                f"Download from HuggingFace:\n"
                f"https://huggingface.co/depth-anything/Depth-Anything-V2-{encoder.capitalize()}")
            return False

        self._set_status(f"Loading {model_name} model...")
        self.model = DepthAnythingV2(**{k: v for k, v in config.items() if k != 'encoder'},
                                     encoder=config['encoder'])
        state_dict = torch.load(ckpt_path, map_location='cpu')
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(DEVICE).eval()
        self.current_model_name = model_name
        self._set_status(f"Model {model_name} loaded on {DEVICE.upper()}.")
        return True

    def run_inference(self):
        if self.original_image is None:
            messagebox.showinfo("No Image", "Please open an image first.")
            return

        self.run_btn.configure(state='disabled')
        self.progress.start(10)

        def _worker():
            try:
                model_name = self.model_var.get()
                if not self._load_model(model_name):
                    return

                self._set_status("Running depth estimation...")
                input_size = self.input_size_var.get()
                self.depth_raw = self.model.infer_image(self.original_image, input_size)
                self._apply_colormap()
                self._set_status(f"Done! Depth range: {self.depth_raw.min():.1f} - {self.depth_raw.max():.1f}")
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self._set_status(f"Error: {e}")
            finally:
                self.root.after(0, self._inference_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _inference_done(self):
        self.progress.stop()
        self.run_btn.configure(state='normal')
        self._display_images()

    def _apply_colormap(self):
        if self.depth_raw is None:
            return
        depth = self.depth_raw.copy()
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        cmap_name = self.cmap_var.get()
        cmap = matplotlib.colormaps.get_cmap(cmap_name)
        colored = (cmap(depth)[:, :, :3] * 255).astype(np.uint8)
        self.depth_colored = Image.fromarray(colored)

    def _recolor_depth(self):
        if self.depth_raw is not None:
            self._apply_colormap()
            self._display_images()

    def save_depth(self):
        if self.depth_colored is None:
            messagebox.showinfo("No Depth", "Generate a depth map first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Colored Depth Map",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All", "*.*")],
            initialfile="depth_colored.png"
        )
        if path:
            self.depth_colored.save(path)
            self._set_status(f"Saved: {path}")

    def save_all(self):
        if self.depth_raw is None:
            messagebox.showinfo("No Depth", "Generate a depth map first.")
            return
        folder = filedialog.askdirectory(title="Select Output Folder")
        if not folder:
            return

        base = os.path.splitext(os.path.basename(self.current_image_path))[0]

        # Save colored depth
        self.depth_colored.save(os.path.join(folder, f"{base}_depth_colored.png"))

        # Save grayscale depth
        depth_norm = (self.depth_raw - self.depth_raw.min()) / (self.depth_raw.max() - self.depth_raw.min() + 1e-8) * 255.0
        gray = Image.fromarray(depth_norm.astype(np.uint8))
        gray.save(os.path.join(folder, f"{base}_depth_gray.png"))

        # Save 16-bit raw depth
        raw_16 = Image.fromarray(self.depth_raw.astype(np.uint16))
        raw_16.save(os.path.join(folder, f"{base}_depth_raw16.png"))

        # Save side-by-side
        orig_rgb = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        h, w = orig_rgb.shape[:2]
        depth_resized = np.array(self.depth_colored.resize((w, h), Image.LANCZOS))
        combined = np.hstack([orig_rgb, depth_resized])
        Image.fromarray(combined).save(os.path.join(folder, f"{base}_comparison.png"))

        self._set_status(f"Saved 4 files to {folder}")


def main():
    root = tk.Tk()

    # Try to set a nicer theme
    style = ttk.Style()
    available = style.theme_names()
    for theme in ['clam', 'alt', 'default']:
        if theme in available:
            style.theme_use(theme)
            break

    app = DepthGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
