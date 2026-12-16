"""Small desktop demo for corrosion segmentation."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from src.config import DEFAULT_MODEL, OUTPUT_DIR, get_model_spec
from src.inference.predict import predict_image


ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE = (
    ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
    / "test"
    / "images"
    / "07.jpg"
)


class CorrosionDemo:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Детекция коррозии — демонстрация")
        self.root.geometry("1100x760")
        self.root.minsize(820, 600)

        self.image_path: Path | None = None
        self.original_photo: ImageTk.PhotoImage | None = None
        self.overlay_photo: ImageTk.PhotoImage | None = None

        spec = get_model_spec(DEFAULT_MODEL)
        device_name = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        )

        header = ttk.Frame(root, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(
            header,
            text="Детекция ржавчины на фотографии",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                f"Модель: {DEFAULT_MODEL}  •  порог: {spec.threshold:.2f}"
                f"  •  устройство: {device_name}"
            ),
        ).pack(anchor="w", pady=(4, 0))

        controls = ttk.Frame(root, padding=(16, 0, 16, 12))
        controls.pack(fill="x")
        self.open_button = ttk.Button(
            controls, text="Выбрать фото…", command=self.choose_image
        )
        self.open_button.pack(side="left")
        self.sample_button = ttk.Button(
            controls,
            text="Загрузить пример проекта",
            command=self.load_sample,
        )
        self.sample_button.pack(side="left", padx=(8, 0))
        self.run_button = ttk.Button(
            controls,
            text="Найти коррозию",
            command=self.run_inference,
            state="disabled",
        )
        self.run_button.pack(side="left", padx=(8, 0))

        self.path_label = ttk.Label(
            root, text="Выберите изображение для демонстрации", padding=(16, 0)
        )
        self.path_label.pack(fill="x")

        images = ttk.Frame(root, padding=16)
        images.pack(fill="both", expand=True)
        images.columnconfigure(0, weight=1)
        images.columnconfigure(1, weight=1)
        images.rowconfigure(1, weight=1)

        ttk.Label(images, text="Исходное фото", anchor="center").grid(
            row=0, column=0, sticky="ew", pady=(0, 6)
        )
        ttk.Label(images, text="Прогноз модели (зелёная маска)", anchor="center").grid(
            row=0, column=1, sticky="ew", pady=(0, 6)
        )
        self.original_label = ttk.Label(
            images, text="Здесь будет исходное фото", anchor="center"
        )
        self.original_label.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.overlay_label = ttk.Label(
            images, text="Здесь появится результат", anchor="center"
        )
        self.overlay_label.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        footer = ttk.Frame(root, padding=(16, 0, 16, 14))
        footer.pack(fill="x")
        self.status = ttk.Label(
            footer, text="Готово. Обработка выполняется локально на этом компьютере."
        )
        self.status.pack(anchor="w")
        self.result_label = ttk.Label(
            footer, text="", font=("Segoe UI", 12, "bold")
        )
        self.result_label.pack(anchor="w", pady=(4, 0))

        if SAMPLE_IMAGE.exists():
            self.set_image(SAMPLE_IMAGE)

    def choose_image(self) -> None:
        selected = filedialog.askopenfilename(
            title="Выберите фотографию",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if selected:
            self.set_image(Path(selected))

    def load_sample(self) -> None:
        if not SAMPLE_IMAGE.exists():
            messagebox.showerror(
                "Пример не найден",
                "В проекте нет демонстрационного фото. Выберите своё изображение.",
            )
            return
        self.set_image(SAMPLE_IMAGE)

    def set_image(self, path: Path) -> None:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                self.original_photo = self.make_preview(image)
            self.image_path = path
            self.path_label.configure(text=str(path))
            self.original_label.configure(image=self.original_photo, text="")
            self.overlay_label.configure(
                image="", text="Нажмите «Найти коррозию»", anchor="center"
            )
            self.overlay_photo = None
            self.result_label.configure(text="")
            self.run_button.configure(state="normal")
            self.status.configure(text="Фото загружено. Можно запускать распознавание.")
        except Exception as exc:
            messagebox.showerror("Не удалось открыть изображение", str(exc))

    @staticmethod
    def make_preview(image: Image.Image) -> ImageTk.PhotoImage:
        preview = image.copy()
        preview.thumbnail((510, 510), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(preview)

    def run_inference(self) -> None:
        if self.image_path is None:
            return
        self.run_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.sample_button.configure(state="disabled")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.status.configure(
            text=f"Обрабатываю фото на {device.upper()}… это может занять немного времени."
        )
        threading.Thread(
            target=self.inference_worker,
            args=(self.image_path, device),
            daemon=True,
        ).start()

    def inference_worker(self, path: Path, device: str) -> None:
        try:
            prediction = predict_image(path, device=device)
            image = prediction["image"]
            mask = prediction["mask"].astype(bool)

            overlay = image.astype(np.float32).copy()
            overlay[mask] = (
                overlay[mask] * 0.45
                + np.array([0, 255, 80], dtype=np.float32) * 0.55
            )
            overlay_image = Image.fromarray(
                np.clip(overlay, 0, 255).astype(np.uint8)
            )
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)

            output_dir = OUTPUT_DIR / "demo"
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"{path.stem}_{timestamp}"
            overlay_path = output_dir / f"{stem}_overlay.png"
            mask_path = output_dir / f"{stem}_mask.png"
            overlay_image.save(overlay_path)
            mask_image.save(mask_path)

            self.root.after(
                0,
                lambda: self.show_result(
                    overlay_image,
                    prediction["corrosion_percent"],
                    prediction["threshold"],
                    device,
                    overlay_path,
                    mask_path,
                ),
            )
        except Exception as exc:
            error = str(exc)
            self.root.after(0, lambda: self.show_error(error))

    def show_result(
        self,
        overlay: Image.Image,
        corrosion_percent: float,
        threshold: float,
        device: str,
        overlay_path: Path,
        mask_path: Path,
    ) -> None:
        self.overlay_photo = self.make_preview(overlay)
        self.overlay_label.configure(image=self.overlay_photo, text="")
        self.result_label.configure(
            text=f"Обнаружено коррозии: {corrosion_percent:.2f}% площади "
            f"(порог {threshold:.2f})"
        )
        self.status.configure(
            text=(
                f"Готово на {device.upper()}. Результаты сохранены в "
                f"{overlay_path.parent}"
            )
        )
        self.open_button.configure(state="normal")
        self.sample_button.configure(state="normal")
        self.run_button.configure(state="normal")

    def show_error(self, error: str) -> None:
        self.status.configure(text="Ошибка при обработке изображения.")
        self.open_button.configure(state="normal")
        self.sample_button.configure(state="normal")
        self.run_button.configure(state="normal")
        messagebox.showerror("Ошибка инференса", error)


def main() -> None:
    root = tk.Tk()
    CorrosionDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
