"""
stitch_screenshots.py

Double-click GUI for stitching a folder of scrolling screenshots into one or
more long images, with smart overlap detection and seam blending.

Reads/writes stitch_config.json next to this script so your settings and last
used folders are remembered between runs.
"""

import json
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from stitch_engine import StitchConfig, stitch_folder

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "stitch_config.json")


def load_config() -> StitchConfig:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return StitchConfig.from_dict(json.load(f))
        except (json.JSONDecodeError, OSError):
            pass
    return StitchConfig()


def save_config(cfg: StitchConfig) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, indent=4)
    except OSError as e:
        print(f"Warning: could not save config: {e}")


class StitchApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Screenshot Stitcher")
        self.geometry("720x600")
        self.minsize(640, 520)

        self.cfg = load_config()
        self.worker: threading.Thread | None = None
        self.stop_requested = False

        self._build_ui()

    # ---------------------------------------------------------------- UI ---
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        folders = ttk.LabelFrame(self, text="Folders")
        folders.pack(fill="x", **pad)

        self.source_var = tk.StringVar(value=self.cfg.LastSourceFolder)
        self.output_var = tk.StringVar(value=self.cfg.LastOutputFolder)

        self._folder_row(folders, "Source folder:", self.source_var, self._pick_source)
        self._folder_row(folders, "Output folder:", self.output_var, self._pick_output)

        settings = ttk.LabelFrame(self, text="Settings")
        settings.pack(fill="x", **pad)
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        self.row_samples_var = tk.IntVar(value=self.cfg.RowSamples)
        self.min_overlap_var = tk.IntVar(value=self.cfg.MinOverlapPixels)
        self.max_error_var = tk.DoubleVar(value=self.cfg.MaxAvgError)
        self.max_search_var = tk.IntVar(value=self.cfg.MaxOverlapSearchPixels)
        self.max_height_var = tk.IntVar(value=self.cfg.MaxOutputHeightPixels)
        self.sort_mode_var = tk.StringVar(value=self.cfg.SortMode)
        self.feather_var = tk.IntVar(value=self.cfg.FeatherPixels)
        self.confidence_var = tk.DoubleVar(value=self.cfg.MinConfidence)
        self.max_overlap_frac_var = tk.DoubleVar(value=self.cfg.MaxOverlapFraction)
        self.ambiguity_ratio_var = tk.DoubleVar(value=self.cfg.AmbiguityMinRatio)

        r = 0
        r = self._setting_row(settings, r, "Row samples", self.row_samples_var,
                               "How many rows of the next image are used as the matching template.")
        r = self._setting_row(settings, r, "Min overlap (px)", self.min_overlap_var,
                               "Overlaps smaller than this are ignored (treated as no overlap).")
        r = self._setting_row(settings, r, "Max avg error", self.max_error_var,
                               "Max allowed average pixel difference (0-255) in the overlap zone.")
        r = self._setting_row(settings, r, "Max search (px, 0=full)", self.max_search_var,
                               "How far up the previous image to search for a match. 0 = whole image.")
        r = self._setting_row(settings, r, "Max output height (px)", self.max_height_var,
                               "Sheets are split into a new output file past this height.")
        r = self._setting_row(settings, r, "Feather blend (px)", self.feather_var,
                               "Width of the seam cross-fade used to hide compression noise.")
        r = self._setting_row(settings, r, "Min confidence (0-1)", self.confidence_var,
                               "Minimum match confidence required to accept an overlap.")
        r = self._setting_row(settings, r, "Max overlap fraction (0-1)", self.max_overlap_frac_var,
                               "Safety cap: an overlap can never consume more than this fraction of "
                               "a screenshot's height. Prevents repetitive content (lists, tables, "
                               "code) from wiping out a whole screenshot as a false 'duplicate'.")
        r = self._setting_row(settings, r, "Ambiguity min ratio", self.ambiguity_ratio_var,
                               "How much better the best match must be than any other distinct "
                               "candidate to be trusted. Raise this if repetitive content still "
                               "causes wrong merges; lower it if genuine overlaps get rejected.")

        ttk.Label(settings, text="Sort mode").grid(row=r, column=0, sticky="w", padx=6, pady=3)
        ttk.Combobox(settings, textvariable=self.sort_mode_var, values=["Name", "Date"],
                     state="readonly", width=10).grid(row=r, column=1, sticky="w", padx=6, pady=3)

        # Buttons
        btn_row = ttk.Frame(self)
        btn_row.pack(fill="x", **pad)
        self.run_btn = ttk.Button(btn_row, text="Stitch Screenshots", command=self._on_run)
        self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(btn_row, text="Stop", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(btn_row, text="Open Output Folder", command=self._open_output).pack(side="right")

        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", **pad)

        log_frame = ttk.LabelFrame(self, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(log_frame, height=16, wrap="word", state="disabled")
        self.log_box.pack(fill="both", expand=True, side="left")
        scroll = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        scroll.pack(side="right", fill="y")
        self.log_box.configure(yscrollcommand=scroll.set)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _folder_row(self, parent, label, var, command):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=6, pady=3)
        ttk.Label(row, text=label, width=14).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Browse...", command=command).pack(side="left")

    def _setting_row(self, parent, r, label, var, tooltip):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(parent, textvariable=var, width=12).grid(row=r, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(parent, text=tooltip, foreground="#666", wraplength=380, justify="left") \
            .grid(row=r, column=2, columnspan=2, sticky="w", padx=6, pady=3)
        return r + 1

    # ----------------------------------------------------------- actions ---
    def _pick_source(self):
        folder = filedialog.askdirectory(title="Select source folder",
                                          initialdir=self.source_var.get() or SCRIPT_DIR)
        if folder:
            self.source_var.set(folder)
            if not self.output_var.get():
                self.output_var.set(os.path.join(folder, "Stitched"))

    def _pick_output(self):
        folder = filedialog.askdirectory(title="Select output folder",
                                          initialdir=self.output_var.get() or SCRIPT_DIR)
        if folder:
            self.output_var.set(folder)

    def _open_output(self):
        folder = self.output_var.get()
        if folder and os.path.isdir(folder):
            if sys.platform.startswith("win"):
                os.startfile(folder)  # type: ignore[attr-defined]
            else:
                self._log(f"Output folder: {folder}")
        else:
            messagebox.showinfo("Screenshot Stitcher", "Output folder does not exist yet.")

    def _log(self, msg: str):
        def append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(0, append)

    def _collect_cfg(self) -> StitchConfig:
        return StitchConfig(
            RowSamples=self.row_samples_var.get(),
            MinOverlapPixels=self.min_overlap_var.get(),
            MaxAvgError=self.max_error_var.get(),
            MaxOverlapSearchPixels=self.max_search_var.get(),
            MaxOutputHeightPixels=self.max_height_var.get(),
            SortMode=self.sort_mode_var.get(),
            FeatherPixels=self.feather_var.get(),
            MinConfidence=self.confidence_var.get(),
            MaxOverlapFraction=self.max_overlap_frac_var.get(),
            AmbiguityMinRatio=self.ambiguity_ratio_var.get(),
            LastSourceFolder=self.source_var.get(),
            LastOutputFolder=self.output_var.get(),
        )

    def _on_run(self):
        source = self.source_var.get().strip()
        output = self.output_var.get().strip()
        if not source or not os.path.isdir(source):
            messagebox.showerror("Screenshot Stitcher", "Please choose a valid source folder.")
            return
        if not output:
            messagebox.showerror("Screenshot Stitcher", "Please choose an output folder.")
            return

        cfg = self._collect_cfg()
        save_config(cfg)

        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.start(12)
        self.stop_requested = False

        def work():
            outputs = []
            try:
                outputs = stitch_folder(
                    source, output, cfg,
                    log=self._log,
                    stop_flag=lambda: self.stop_requested,
                )
            except Exception as e:  # noqa: BLE001 - surface any error to the user
                self._log(f"ERROR: {e}")
            finally:
                self.after(0, lambda: self._on_finished(outputs))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _on_stop(self):
        self.stop_requested = True
        self.stop_btn.configure(state="disabled")

    def _on_finished(self, outputs=None):
        self.progress.stop()
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if outputs:
            self._open_output()

    def _on_close(self):
        self.stop_requested = True
        save_config(self._collect_cfg())
        self.destroy()


def main():
    app = StitchApp()
    app.mainloop()


if __name__ == "__main__":
    main()
