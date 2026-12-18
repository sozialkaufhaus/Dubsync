"""Simple 1-click Tkinter GUI launcher for Dubsync."""

from __future__ import annotations

import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from app.inputs.web_camera import get_local_ip
from app.profiles import PROFILES

ROOT_DIR = Path(__file__).resolve().parent.parent


class DubsyncGUI:
    """User-friendly desktop window for starting/stopping Dubsync modes."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Dubsync – Live-Dubbing für Xbox-Spiele")
        self.root.geometry("580x530")
        self.root.resizable(False, False)
        self.root.configure(bg="#11141a")

        self._proc: subprocess.Popen[str] | None = None
        self._speaker_var = tk.BooleanVar(value=True)
        self._pitch_var = tk.BooleanVar(value=True)
        self._duck_var = tk.BooleanVar(value=True)
        self._duck_level_var = tk.IntVar(value=25)
        self._speed_var = tk.DoubleVar(value=0.92)
        self._ssl_var = tk.BooleanVar(value=True)
        self._profile_names = {p.display_name: p.key for p in PROFILES.values()}
        self._profile_var = tk.StringVar(value=PROFILES["gta-remote-play"].display_name)
        self._ocr_names = {
            "RapidOCR (ONNX – zuverlässig)": "rapidocr",
            "Windows Deutsch-OCR (winocr – experimentell)": "winocr",
        }
        self._ocr_var = tk.StringVar(value="RapidOCR (ONNX – zuverlässig)")
        self._tts_names = {
            "Hybrid (Lokal Jason/Lucia + Edge-HD Nebenrollen)": "auto",
            "Edge-TTS (Alle Stimmen Studio-HD, Online)": "edge",
            "Nur Lokal (Piper Offline)": "piper",
        }
        self._tts_var = tk.StringVar(value="Hybrid (Lokal Jason/Lucia + Edge-HD Nebenrollen)")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        fg = "#f1f5f9"
        muted = "#94a3b8"
        card = "#1a1f29"

        tk.Label(
            self.root,
            text="Dubsync – Echtzeit-Untertitel-Vorlesen",
            font=("Segoe UI", 14, "bold"),
            bg="#11141a",
            fg=fg,
        ).pack(pady=(14, 2))

        tk.Label(
            self.root,
            text="10 kostenlose deutsche Stimmen (live) + automatische GTA Sprecher-Erkennung",
            font=("Segoe UI", 9),
            bg="#11141a",
            fg=muted,
        ).pack(pady=(0, 12))

        opts = tk.Frame(self.root, bg=card, padx=12, pady=10)
        opts.pack(fill=tk.X, padx=16, pady=(0, 10))

        prof_row = tk.Frame(opts, bg=card)
        prof_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            prof_row,
            text="Profil:",
            bg=card,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.profile_combo = ttk.Combobox(
            prof_row,
            textvariable=self._profile_var,
            values=list(self._profile_names.keys()),
            state="readonly",
            width=36,
        )
        self.profile_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ocr_row = tk.Frame(opts, bg=card)
        ocr_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            ocr_row,
            text="OCR:",
            bg=card,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 14))
        self.ocr_combo = ttk.Combobox(
            ocr_row,
            textvariable=self._ocr_var,
            values=list(self._ocr_names.keys()),
            state="readonly",
            width=36,
        )
        self.ocr_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tts_row = tk.Frame(opts, bg=card)
        tts_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            tts_row,
            text="Stimmen:",
            bg=card,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.tts_combo = ttk.Combobox(
            tts_row,
            textvariable=self._tts_var,
            values=list(self._tts_names.keys()),
            state="readonly",
            width=36,
        )
        self.tts_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Checkbutton(
            opts,
            text="Sprecher-Erkennung aktiv (erkennt 'Name: Text' und wechselt Stimmen)",
            variable=self._speaker_var,
            bg=card,
            fg=fg,
            selectcolor="#0f1115",
            activebackground=card,
            activeforeground=fg,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        tk.Checkbutton(
            opts,
            text="Stimm-Erkennung aus Spielton (Pitch/F0 ohne Namen im Untertitel)",
            variable=self._pitch_var,
            bg=card,
            fg=fg,
            selectcolor="#0f1115",
            activebackground=card,
            activeforeground=fg,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 0))

        tk.Checkbutton(
            opts,
            text="Audio-Ducking (Spielton waehrend des Vorlesens automatisch leiser regeln)",
            variable=self._duck_var,
            bg=card,
            fg=fg,
            selectcolor="#0f1115",
            activebackground=card,
            activeforeground=fg,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 0))

        sliders = tk.Frame(opts, bg=card)
        sliders.pack(fill=tk.X, pady=(6, 2))
        tk.Label(sliders, text="Ducking (%):", bg=card, fg=muted, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Scale(
            sliders,
            from_=10,
            to=80,
            orient=tk.HORIZONTAL,
            variable=self._duck_level_var,
            bg=card,
            fg=fg,
            highlightthickness=0,
            length=110,
            showvalue=True,
        ).pack(side=tk.LEFT, padx=(4, 14))
        tk.Label(sliders, text="Sprechtempo:", bg=card, fg=muted, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Scale(
            sliders,
            from_=0.75,
            to=1.15,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self._speed_var,
            bg=card,
            fg=fg,
            highlightthickness=0,
            length=110,
            showvalue=True,
        ).pack(side=tk.LEFT, padx=(4, 0))

        tk.Checkbutton(
            opts,
            text="HTTPS (SSL) für Handy-Kamera im WLAN aktivieren (empfohlen)",
            variable=self._ssl_var,
            bg=card,
            fg=fg,
            selectcolor="#0f1115",
            activebackground=card,
            activeforeground=fg,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 0))

        btns = tk.Frame(self.root, bg="#11141a")
        btns.pack(fill=tk.X, padx=16, pady=4)

        self.btn_screen = tk.Button(
            btns,
            text="▶ PC Screen-Capture starten",
            command=lambda: self._start_mode("screen", select_roi=False),
            bg="#00e676",
            fg="#062814",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_screen.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))

        self.btn_roi = tk.Button(
            btns,
            text="Bereich neu wählen",
            command=lambda: self._start_mode("screen", select_roi=True),
            bg="#263042",
            fg=fg,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_roi.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_web = tk.Button(
            btns,
            text="📱 Handy-Kamera",
            command=lambda: self._start_mode("web"),
            bg="#38bdf8",
            fg="#082032",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_web.pack(side=tk.LEFT, expand=True, fill=tk.X)

        self.btn_stop = tk.Button(
            self.root,
            text="■ Stoppen",
            command=self._stop_process,
            bg="#ff5252",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            pady=7,
            state=tk.DISABLED,
            cursor="hand2",
        )
        self.btn_stop.pack(fill=tk.X, padx=16, pady=(6, 8))

        self.status_label = tk.Label(
            self.root,
            text="Status: Bereit",
            font=("Segoe UI", 9, "bold"),
            bg="#11141a",
            fg="#00e676",
            anchor="w",
        )
        self.status_label.pack(fill=tk.X, padx=16)

        self.log_box = scrolledtext.ScrolledText(
            self.root,
            height=10,
            bg="#0b0d12",
            fg="#cbd5e1",
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 14))

    def _append_log(self, line: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, line)
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _set_running(self, running: bool, status_text: str) -> None:
        state_start = tk.DISABLED if running else tk.NORMAL
        self.btn_screen.configure(state=state_start)
        self.btn_roi.configure(state=state_start)
        self.btn_web.configure(state=state_start)
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.status_label.configure(text=f"Status: {status_text}")

    def _start_mode(self, mode: str, select_roi: bool = False) -> None:
        if self._proc is not None and self._proc.poll() is None:
            messagebox.showinfo("Dubsync", "Es läuft bereits ein Modus. Bitte zuerst stoppen.")
            return

        profile_key = self._profile_names.get(self._profile_var.get(), "gta-remote-play")
        ocr_key = self._ocr_names.get(self._ocr_var.get(), "rapidocr")
        tts_key = self._tts_names.get(self._tts_var.get(), "auto")
        cmd = [
            sys.executable,
            "-u",
            str(ROOT_DIR / "main.py"),
            "--mode",
            mode,
            "--profile",
            profile_key,
            "--ocr",
            ocr_key,
            "--tts",
            tts_key,
        ]
        if select_roi:
            cmd.append("--select-roi")
        if not self._speaker_var.get():
            cmd.append("--no-speaker-detection")
        if not self._pitch_var.get():
            cmd.append("--no-pitch-detection")
        if not self._duck_var.get():
            cmd.append("--no-audio-ducking")
        else:
            cmd.extend(["--duck-level", f"{self._duck_level_var.get() / 100.0:.2f}"])
        cmd.extend(["--speed", f"{self._speed_var.get():.2f}"])
        if mode == "web" and self._ssl_var.get():
            cmd.append("--ssl")

        self._append_log(f"\n--- Starte {mode.upper()} ---\n")
        if mode == "web":
            scheme = "https" if self._ssl_var.get() else "http"
            ip = get_local_ip()
            self._append_log(f"Handy-Link im WLAN: {scheme}://{ip}:8000\n")

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._set_running(True, f"{mode.upper()} aktiv")

        threading.Thread(target=self._read_output, daemon=True).start()

    def _read_output(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.root.after(0, self._append_log, line)
        code = proc.wait()
        self.root.after(0, self._on_proc_exit, code)

    def _on_proc_exit(self, code: int) -> None:
        self._proc = None
        self._set_running(False, f"Beendet (Code {code})")

    def _stop_process(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._append_log("--- Gestoppt ---\n")

    def _on_close(self) -> None:
        self._stop_process()
        self.root.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    DubsyncGUI(root)
    root.mainloop()
