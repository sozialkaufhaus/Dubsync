"""Mode 1: PC Screen Capture via mss with interactive Tkinter ROI bounding-box selector."""

from __future__ import annotations

import logging
import time

import mss
import numpy as np

from app.config import ROI_CONFIG_PATH, AppConfig, ScreenROI
from app.inputs.base import BaseInput
from app.pipeline import SubtitlePipeline

logger = logging.getLogger(__name__)


def select_roi_interactive(monitor_index: int = 1) -> ScreenROI:
    """Open a semi-transparent fullscreen overlay to drag-select the subtitle area."""
    import tkinter as tk

    with mss.mss() as sct:
        monitors = sct.monitors
        mon = monitors[monitor_index] if monitor_index < len(monitors) else monitors[1]

    selection: dict[str, int] = {}

    root = tk.Tk()
    root.title("Dubsync - Untertitel-Bereich markieren (ESC zum Abbrechen)")
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.35)
    root.configure(bg="black")

    canvas = tk.Canvas(root, cursor="cross", bg="black", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)

    canvas.create_text(
        mon["width"] // 2,
        48,
        text="Ziehe mit der Maus ein Rechteck über den Untertitel-Bereich (ESC = Abbrechen)",
        fill="yellow",
        font=("Segoe UI", 16, "bold"),
    )

    start_x = 0
    start_y = 0
    rect_id: int | None = None

    def on_press(event: tk.Event) -> None:
        nonlocal start_x, start_y, rect_id
        start_x, start_y = event.x, event.y
        if rect_id is not None:
            canvas.delete(rect_id)
        rect_id = canvas.create_rectangle(
            start_x, start_y, start_x, start_y, outline="#00FF88", width=3
        )

    def on_drag(event: tk.Event) -> None:
        if rect_id is not None:
            canvas.coords(rect_id, start_x, start_y, event.x, event.y)

    def on_release(event: tk.Event) -> None:
        x1, x2 = sorted((start_x, event.x))
        y1, y2 = sorted((start_y, event.y))
        if (x2 - x1) >= 20 and (y2 - y1) >= 15:
            selection["left"] = mon["left"] + x1
            selection["top"] = mon["top"] + y1
            selection["width"] = x2 - x1
            selection["height"] = y2 - y1
            root.destroy()

    def on_escape(_event: tk.Event) -> None:
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", on_escape)
    root.mainloop()

    if not selection:
        raise RuntimeError("ROI selection cancelled by user.")

    roi = ScreenROI(
        left=selection["left"],
        top=selection["top"],
        width=selection["width"],
        height=selection["height"],
        monitor=monitor_index,
    )
    roi.save(ROI_CONFIG_PATH)
    logger.info("Saved ROI to %s: %s", ROI_CONFIG_PATH, roi)
    return roi


class ScreenCaptureInput(BaseInput):
    """Captures a screen bounding box periodically via mss and feeds SubtitlePipeline."""

    def __init__(
        self,
        config: AppConfig,
        pipeline: SubtitlePipeline,
        select_roi: bool = False,
        use_profile_roi: bool = False,
    ) -> None:
        self.config = config
        self.pipeline = pipeline
        self.roi = self._resolve_roi(select_roi, use_profile_roi)

    def _resolve_roi(self, force_select: bool, use_profile_roi: bool) -> ScreenROI:
        if force_select:
            return select_roi_interactive(self.config.roi.monitor)
        loaded = ScreenROI.load(ROI_CONFIG_PATH)
        if loaded is not None:
            logger.info("Loaded saved ROI from %s: %s", ROI_CONFIG_PATH, loaded)
            return loaded
        if use_profile_roi:
            logger.info("Using profile ROI: %s", self.config.roi)
            return self.config.roi
        logger.info("No saved ROI found; launching interactive selector.")
        return select_roi_interactive(self.config.roi.monitor)

    def run(self) -> None:
        interval = 1.0 / max(0.2, self.config.fps)
        bbox = self.roi.to_mss_dict()
        logger.info("Starting screen capture at %.1f FPS on region %s", self.config.fps, bbox)

        self.pipeline.start()
        try:
            with mss.mss() as sct:
                while True:
                    loop_start = time.monotonic()
                    raw = sct.grab(bbox)
                    # mss returns BGRA; slice to BGR for OpenCV/RapidOCR
                    frame = np.asarray(raw)[:, :, :3]
                    self.pipeline.process_frame(frame)

                    elapsed = time.monotonic() - loop_start
                    sleep_time = interval - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
        except KeyboardInterrupt:
            logger.info("Screen capture stopped by user.")
        finally:
            self.pipeline.stop()
