"""MarsVision — a friendly, monochrome desktop app for Mars crater exploration.

Design language:
    * Pure black & white (with gray tones only), generous whitespace.
    * Human, plain-language copy ("Choose a photo of Mars", "Looking closely…").
    * Motion everywhere it helps: count-up metrics, a scan-line sweep while the
      model thinks, fade-in results, typewriter summary.

Run with:
    python app/desktop_app.py
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Make src/ importable when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marsvision.config import load_config                       # noqa: E402
from marsvision.detection.detector import CraterDetector        # noqa: E402
from marsvision.analysis.statistics import compute_statistics   # noqa: E402
from marsvision.analysis.heatmap import density_heatmap         # noqa: E402
from marsvision.analysis.terrain import classify_terrain        # noqa: E402
from marsvision.analysis.summary import generate_summary        # noqa: E402
from marsvision.utils.viz import draw_detections                # noqa: E402

# ----------------------------- monochrome palette ---------------------------
WHITE  = "#ffffff"
BLACK  = "#0a0a0a"
INK    = "#111111"   # buttons
GRAY_1 = "#f5f5f5"   # cards
GRAY_2 = "#e6e6e6"   # borders
GRAY_3 = "#9b9b9b"   # muted text
GRAY_4 = "#555555"   # secondary text

ctk.set_appearance_mode("light")
FONT = "Segoe UI"


# ============================ small animation kit ============================
def ease_out_cubic(t: float) -> float:
    """Classic easing curve: fast start, gentle landing (t in 0..1)."""
    return 1 - (1 - t) ** 3


class MarsVisionApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__(fg_color=WHITE)
        self.cfg = load_config()
        self.detector: CraterDetector | None = None
        self.rgb: np.ndarray | None = None
        self._annotated: np.ndarray | None = None
        self._preview_pil: Image.Image | None = None   # resized preview for scan anim
        self._scanning = False
        self._pulse_on = False

        self.title("MarsVision — explore the surface of Mars")
        self.geometry("1360x870")
        self.minsize(1100, 720)

        self._fonts()
        self._build()

    # ------------------------------------------------------------------ fonts
    def _fonts(self) -> None:
        self.f_hero    = ctk.CTkFont(FONT, 26, "bold")
        self.f_title   = ctk.CTkFont(FONT, 15, "bold")
        self.f_body    = ctk.CTkFont(FONT, 13)
        self.f_small   = ctk.CTkFont(FONT, 11)
        self.f_metric  = ctk.CTkFont(FONT, 30, "bold")
        self.f_caption = ctk.CTkFont(FONT, 10)
        self.f_button  = ctk.CTkFont(FONT, 14, "bold")
        self.f_mono    = ctk.CTkFont("Consolas", 12)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        self._build_header(main)
        self._build_metrics(main)
        self._build_tabs(main)

    # ---- Sidebar ----
    def _build_sidebar(self) -> None:
        sb = ctk.CTkFrame(self, width=280, corner_radius=20, fg_color=GRAY_1,
                          border_width=1, border_color=GRAY_2)
        sb.grid(row=0, column=0, sticky="nsw", padx=20, pady=20)
        sb.grid_propagate(False)

        ctk.CTkLabel(sb, text="MarsVision", font=self.f_hero,
                     text_color=BLACK).pack(padx=24, pady=(28, 0), anchor="w")
        ctk.CTkLabel(sb, text="Hi! Let's explore Mars together.", font=self.f_body,
                     text_color=GRAY_4).pack(padx=24, pady=(2, 24), anchor="w")

        # Step 1
        ctk.CTkLabel(sb, text="STEP 1", font=self.f_caption,
                     text_color=GRAY_3).pack(padx=24, anchor="w")
        self.btn_open = ctk.CTkButton(
            sb, text="Choose a photo of Mars", font=self.f_button, height=46,
            corner_radius=14, fg_color=INK, hover_color="#333333",
            text_color=WHITE, command=self.open_image)
        self.btn_open.pack(fill="x", padx=20, pady=(4, 20))

        # Step 2 — fine-tuning (plain-language labels + hints)
        ctk.CTkLabel(sb, text="STEP 2 · FINE-TUNE (OPTIONAL)", font=self.f_caption,
                     text_color=GRAY_3).pack(padx=24, anchor="w", pady=(0, 2))

        self.conf = self._slider(sb, "How sure should I be?",
                                 "Higher = fewer, safer detections",
                                 0.05, 0.95, float(self.cfg.detection.conf_threshold))
        self.sigma = self._slider(sb, "Heatmap softness",
                                  "How smooth the density map looks",
                                  5, 100, 25, fmt="{:.0f}")

        ctk.CTkLabel(sb, text="Metres per pixel", font=self.f_body,
                     text_color=BLACK).pack(anchor="w", padx=24, pady=(10, 0))
        ctk.CTkLabel(sb, text="How much ground one pixel covers",
                     font=self.f_small, text_color=GRAY_3).pack(anchor="w", padx=24)
        self.mpp = ctk.CTkEntry(sb, height=34, corner_radius=10, fg_color=WHITE,
                                border_color=GRAY_2, text_color=BLACK)
        self.mpp.insert(0, str(self.cfg.scale.meters_per_pixel))
        self.mpp.pack(fill="x", padx=20, pady=(4, 0))

        # Step 3
        ctk.CTkLabel(sb, text="STEP 3", font=self.f_caption,
                     text_color=GRAY_3).pack(padx=24, anchor="w", pady=(20, 0))
        self.btn_analyze = ctk.CTkButton(
            sb, text="Find the craters  →", font=self.f_button, height=52,
            corner_radius=14, fg_color=BLACK, hover_color="#333333",
            text_color=WHITE, command=self.analyze)
        self.btn_analyze.pack(fill="x", padx=20, pady=(4, 10))

        self.btn_save = ctk.CTkButton(
            sb, text="Save the result", font=self.f_body, height=38,
            corner_radius=12, fg_color=GRAY_1, hover_color=GRAY_2,
            border_width=1, border_color=BLACK, text_color=BLACK,
            command=self.save_annotated)
        self.btn_save.pack(fill="x", padx=20)

        self.progress = ctk.CTkProgressBar(sb, mode="indeterminate",
                                           progress_color=BLACK, fg_color=GRAY_2,
                                           height=4)

        ctk.CTkLabel(sb, text="Runs 100% on your PC · YOLOv11",
                     font=self.f_caption, text_color=GRAY_3).pack(side="bottom", pady=16)

    def _slider(self, parent, label: str, hint: str, lo: float, hi: float,
                init: float, fmt: str = "{:.2f}") -> ctk.CTkSlider:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=24, pady=(10, 0))
        ctk.CTkLabel(row, text=label, font=self.f_body, text_color=BLACK).pack(side="left")
        val_lbl = ctk.CTkLabel(row, text=fmt.format(init), font=self.f_mono,
                               text_color=BLACK)
        val_lbl.pack(side="right")
        ctk.CTkLabel(parent, text=hint, font=self.f_small,
                     text_color=GRAY_3).pack(anchor="w", padx=24)

        slider = ctk.CTkSlider(parent, from_=lo, to=hi, progress_color=BLACK,
                               button_color=BLACK, button_hover_color=GRAY_4,
                               fg_color=GRAY_2,
                               command=lambda v: val_lbl.configure(text=fmt.format(v)))
        slider.set(init)
        slider.pack(fill="x", padx=22, pady=(4, 2))
        return slider

    # ---- Header ----
    def _build_header(self, parent) -> None:
        head = ctk.CTkFrame(parent, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ctk.CTkLabel(head, text="Mission control", font=self.f_hero,
                     text_color=BLACK).pack(side="left")
        self.status = ctk.CTkLabel(head, text="○  Ready when you are",
                                   font=self.f_mono, text_color=GRAY_4)
        self.status.pack(side="right")

    def _set_status(self, text: str, color: str = GRAY_4) -> None:
        self.status.configure(text=text, text_color=color)

    # ---- Metric cards ----
    def _build_metrics(self, parent) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        self.metric_labels: dict[str, ctk.CTkLabel] = {}
        caps = [("craters", "CRATERS FOUND"), ("avg", "TYPICAL SIZE"),
                ("big", "BIGGEST ONE"), ("dens", "PER KM²"), ("terr", "TERRAIN")]
        for i, (key, cap) in enumerate(caps):
            row.grid_columnconfigure(i, weight=1)
            card = ctk.CTkFrame(row, corner_radius=18, fg_color=WHITE,
                                border_width=1, border_color=GRAY_2)
            card.grid(row=0, column=i, sticky="ew", padx=6)
            val = ctk.CTkLabel(card, text="—", font=self.f_metric, text_color=BLACK)
            val.pack(pady=(18, 0))
            ctk.CTkLabel(card, text=cap, font=self.f_caption,
                         text_color=GRAY_3).pack(pady=(0, 16))
            self.metric_labels[key] = val

    # ---- Tabs ----
    def _build_tabs(self, parent) -> None:
        # NOTE: CTkTabview has a single text colour for selected AND unselected
        # tabs — so both pill colours must suit white text. Selected = black,
        # unselected = mid gray. Still strictly monochrome.
        self.tabs = ctk.CTkTabview(
            parent, corner_radius=20, fg_color=GRAY_1,
            border_width=1, border_color=GRAY_2,
            segmented_button_fg_color=GRAY_1,
            segmented_button_selected_color=BLACK,
            segmented_button_selected_hover_color="#333333",
            segmented_button_unselected_color="#7a7a7a",
            segmented_button_unselected_hover_color=GRAY_4,
            text_color=WHITE, text_color_disabled=GRAY_3)
        self.tabs.grid(row=2, column=0, sticky="nsew")
        self.TAB_LOOK, self.TAB_HEAT, self.TAB_SIZES, self.TAB_LAND, self.TAB_STORY = (
            "The image", "Where they cluster", "How big they are",
            "What the land is like", "The story")
        for name in [self.TAB_LOOK, self.TAB_HEAT, self.TAB_SIZES,
                     self.TAB_LAND, self.TAB_STORY]:
            self.tabs.add(name)

        # The image: original | detections side by side.
        det = self.tabs.tab(self.TAB_LOOK)
        det.grid_columnconfigure((0, 1), weight=1)
        det.grid_rowconfigure(0, weight=1)
        self.lbl_orig = ctk.CTkLabel(
            det, text="Drop by Step 1 and choose a photo —\nI'll take it from there.",
            font=self.f_body, text_color=GRAY_3)
        self.lbl_orig.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.lbl_annot = ctk.CTkLabel(det, text="", font=self.f_body, text_color=GRAY_3)
        self.lbl_annot.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        heat = self.tabs.tab(self.TAB_HEAT)
        heat.grid_columnconfigure(0, weight=1)
        heat.grid_rowconfigure(0, weight=1)
        self.lbl_heat = ctk.CTkLabel(heat, text="After the scan, a brightness map shows "
                                     "where craters bunch together.",
                                     font=self.f_body, text_color=GRAY_3)
        self.lbl_heat.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        story = self.tabs.tab(self.TAB_STORY)
        story.grid_columnconfigure(0, weight=1)
        story.grid_rowconfigure(0, weight=1)
        self.txt_summary = ctk.CTkTextbox(story, fg_color=WHITE, text_color=BLACK,
                                          corner_radius=16, border_width=1,
                                          border_color=GRAY_2,
                                          font=ctk.CTkFont(FONT, 15), wrap="word")
        self.txt_summary.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

    # ================================ animations =============================
    def _animate_number(self, label: ctk.CTkLabel, target: float, fmt: str,
                        duration: int = 800, _start: float | None = None,
                        _t0: float = 0.0) -> None:
        """Count a label up from 0 to `target` with an ease-out curve."""
        steps = max(1, duration // 33)

        def tick(i: int = 0) -> None:
            t = ease_out_cubic(min(1.0, i / steps))
            label.configure(text=fmt.format(target * t))
            if i < steps:
                self.after(33, tick, i + 1)
            else:
                label.configure(text=fmt.format(target))
        tick()

    def _start_scan_anim(self) -> None:
        """Sweep a thin scan line down the preview while the model works."""
        if self._preview_pil is None:
            return
        self._scanning = True
        self._scan_y = 0.0

        def tick() -> None:
            if not self._scanning or self._preview_pil is None:
                return
            frame = self._preview_pil.copy()
            draw = ImageDraw.Draw(frame)
            w, h = frame.size
            y = int(self._scan_y * h)
            # A crisp line + a soft trailing band, all monochrome.
            draw.rectangle([0, max(0, y - 14), w, y], fill=None, outline=None)
            band = frame.crop((0, max(0, y - 14), w, min(h, y + 2))).point(
                lambda p: min(255, int(p * 1.45)))
            frame.paste(band, (0, max(0, y - 14)))
            draw.line([(0, y), (w, y)], fill=WHITE, width=2)
            draw.line([(0, y + 1), (w, y + 1)], fill=BLACK, width=1)

            photo = ctk.CTkImage(light_image=frame, size=frame.size)
            self.lbl_annot.configure(image=photo, text="")
            self.lbl_annot._mv_ref = photo
            self._scan_y = (self._scan_y + 0.012) % 1.0
            self.after(33, tick)
        tick()

    def _stop_scan_anim(self) -> None:
        self._scanning = False

    def _pulse_status(self, base: str) -> None:
        """Blink the status dot (● / ○) while working."""
        self._pulse_on = True

        def tick(state: bool = True) -> None:
            if not self._pulse_on:
                return
            self.status.configure(text=("●  " if state else "○  ") + base)
            self.after(420, tick, not state)
        tick()

    def _stop_pulse(self) -> None:
        self._pulse_on = False

    def _fade_in_image(self, label: ctk.CTkLabel, img: np.ndarray,
                       max_w: int = 620, max_h: int = 520, steps: int = 9) -> None:
        """Blend an image in from white — a gentle reveal."""
        pil = self._fit(img, max_w, max_h)
        white = Image.new("RGB", pil.size, WHITE)

        def tick(i: int = 1) -> None:
            alpha = ease_out_cubic(i / steps)
            frame = Image.blend(white, pil, alpha)
            photo = ctk.CTkImage(light_image=frame, size=frame.size)
            label.configure(image=photo, text="")
            label._mv_ref = photo
            if i < steps:
                self.after(30, tick, i + 1)
        tick()

    def _typewriter(self, text: str, chunk: int = 3) -> None:
        """Type the story out a few characters at a time."""
        self.txt_summary.delete("1.0", "end")

        def tick(i: int = 0) -> None:
            if i >= len(text):
                return
            self.txt_summary.insert("end", text[i:i + chunk])
            self.txt_summary.see("end")
            self.after(12, tick, i + chunk)
        tick()

    # ================================ helpers ================================
    def _fit(self, img: np.ndarray, max_w: int, max_h: int) -> Image.Image:
        h, w = img.shape[:2]
        scale = min(max_w / w, max_h / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return Image.fromarray(img).resize(size, Image.LANCZOS)

    def _show_image(self, label: ctk.CTkLabel, img: np.ndarray,
                    max_w: int = 620, max_h: int = 520) -> None:
        pil = self._fit(img, max_w, max_h)
        photo = ctk.CTkImage(light_image=pil, size=pil.size)
        label.configure(image=photo, text="")
        label._mv_ref = photo

    def _embed_figure(self, tab_name: str, fig: Figure) -> None:
        tab = self.tabs.tab(tab_name)
        for child in tab.winfo_children():
            child.destroy()
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

    def _style_axes(self, ax) -> None:
        ax.set_facecolor(WHITE)
        ax.tick_params(colors=BLACK, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(GRAY_2)
        ax.grid(color=GRAY_2, linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)

    def _mono_heat_overlay(self, density: np.ndarray) -> np.ndarray:
        """Monochrome heatmap: dim the photo, let dense areas glow white."""
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        base = (gray * 0.45).astype(np.uint8)
        glow = (density * 255).astype(np.uint8)
        out = cv2.add(base, glow)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)

    # ================================ actions ================================
    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a photo of Mars",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Hmm", f"I couldn't read that file:\n{path}")
            return
        self.rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._preview_pil = self._fit(self.rgb, 620, 520)
        self._fade_in_image(self.lbl_orig, self.rgb)
        self.lbl_annot.configure(image=None,
                                 text='Nice choice. Hit "Find the craters" →')
        self._set_status(f"○  Loaded {Path(path).name}", BLACK)

    def analyze(self) -> None:
        if self.rgb is None:
            messagebox.showinfo("One thing first", "Choose a photo of Mars first (Step 1).")
            return
        self.btn_analyze.configure(state="disabled", text="Looking closely…")
        self.progress.pack(fill="x", padx=20, pady=(10, 0))
        self.progress.start()
        self._pulse_status("Scanning the surface…")
        self._start_scan_anim()
        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _run_pipeline(self) -> None:
        try:
            if self.detector is None:
                self.detector = CraterDetector.from_config(self.cfg)
            self.detector.conf = float(self.conf.get())
            try:
                mpp = float(self.mpp.get())
            except ValueError:
                mpp = float(self.cfg.scale.meters_per_pixel)

            dets = self.detector.detect(self.rgb)
            stats = compute_statistics(dets, self.rgb.shape, mpp)
            terrain, tscores = classify_terrain(self.rgb, stats.total_craters)
            summary = generate_summary(stats, terrain,
                                       use_llm=self.cfg.summary.use_llm,
                                       model=self.cfg.summary.model)
            # White boxes + labels keep the monochrome look.
            annotated = draw_detections(self.rgb, dets, meters_per_pixel=mpp,
                                        box_color=(255, 255, 255))
            density = density_heatmap(dets, self.rgb.shape, sigma=float(self.sigma.get()))
            self._annotated = annotated

            self.after(0, lambda: self._render_results(
                stats, terrain, tscores, summary, annotated, density))
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            self.after(0, lambda: messagebox.showerror("That didn't work", msg))
            self.after(0, lambda: self._finish(error=True))

    def _finish(self, error: bool = False) -> None:
        self._stop_scan_anim()
        self._stop_pulse()
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_analyze.configure(state="normal", text="Find the craters  →")
        if error:
            self._set_status("✕  Something went wrong — try again?", BLACK)

    def _render_results(self, stats, terrain, tscores, summary, annotated, density) -> None:
        self._finish()

        # Animated count-ups for the metric cards.
        self._animate_number(self.metric_labels["craters"], stats.total_craters, "{:.0f}")
        self._animate_number(self.metric_labels["avg"], stats.avg_diameter_m, "{:.0f} m")
        self._animate_number(self.metric_labels["big"], stats.max_diameter_m, "{:.0f} m")
        self._animate_number(self.metric_labels["dens"], stats.crater_density_per_km2, "{:.1f}")
        self.metric_labels["terr"].configure(text=terrain.upper())

        # Fade the results in.
        self._fade_in_image(self.lbl_annot, annotated)
        self._fade_in_image(self.lbl_heat, self._mono_heat_overlay(density),
                            max_w=1100, max_h=560)

        # Size histogram — black on white.
        fig = Figure(figsize=(7, 4), facecolor=WHITE, tight_layout=True)
        ax = fig.add_subplot(111)
        self._style_axes(ax)
        if stats.diameters_m:
            ax.hist(stats.diameters_m, bins=20, color=BLACK, edgecolor=WHITE)
        ax.set_title("How big the craters are", color=BLACK, fontsize=13)
        ax.set_xlabel("Diameter (metres)", color=BLACK)
        ax.set_ylabel("How many", color=BLACK)
        self._embed_figure(self.TAB_SIZES, fig)

        # Terrain — winner in black, the rest in gray.
        figt = Figure(figsize=(7, 4), facecolor=WHITE, tight_layout=True)
        axt = figt.add_subplot(111)
        self._style_axes(axt)
        winner = max(tscores, key=tscores.get)
        colors = [BLACK if k == winner else GRAY_2 for k in tscores]
        axt.bar(list(tscores), list(tscores.values()), color=colors, edgecolor=WHITE)
        axt.set_title(f"The land here looks mostly {winner}", color=BLACK, fontsize=13)
        axt.set_ylabel("Score", color=BLACK)
        self._embed_figure(self.TAB_LAND, figt)

        # Typewriter story.
        self._typewriter(summary.replace("**", ""))

        n = stats.total_craters
        friendly = ("✓  All done — I couldn't find any craters here"
                    if n == 0 else f"✓  All done — I found {n} crater{'s' if n != 1 else ''}")
        self._set_status(friendly, BLACK)

    def save_annotated(self) -> None:
        if self._annotated is None:
            messagebox.showinfo("Not yet", "Run an analysis first, then save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
            initialfile="marsvision_result.jpg")
        if path:
            cv2.imwrite(path, cv2.cvtColor(self._annotated, cv2.COLOR_RGB2BGR))
            self._set_status(f"✓  Saved {Path(path).name}", BLACK)


if __name__ == "__main__":
    MarsVisionApp().mainloop()
