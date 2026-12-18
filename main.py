"""CLI entry point for Dubsync Live-Dubbing."""

from __future__ import annotations

import argparse
import logging
import sys

from app.config import AppConfig
from app.inputs.screen_capture import ScreenCaptureInput
from app.inputs.web_camera import WebCameraInput
from app.pipeline import SubtitlePipeline
from app.profiles import PROFILES, apply_profile


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dubsync: Echtzeit-Untertitel-Vorlesen (Live-Dubbing) für Xbox-Spiele"
    )
    parser.add_argument(
        "--mode",
        choices=["screen", "web"],
        default="screen",
        help="Eingabe-Modus: 'screen' (PC Screen-Capture) oder 'web' (Handy-Kamera Web-App)",
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="gta-remote-play",
        help="Voreinstellung (Standard: gta-remote-play).",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Im Screen-Modus den Untertitel-Bereich neu per Maus auswählen.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Abtastrate im Screen-Modus (Standard: Profilwert, z. B. 5.0 FPS = 200 ms).",
    )
    parser.add_argument(
        "--ocr",
        choices=["rapidocr", "winocr", "easyocr", "tesseract"],
        default="rapidocr",
        help="OCR-Engine (Standard: rapidocr = zuverlässig; Alternativ: winocr).",
    )
    parser.add_argument(
        "--tts",
        choices=["auto", "hybrid", "piper", "edge"],
        default="auto",
        help="TTS-Engine: 'auto'/'hybrid' (Piper fuer Jason/Lucia + Edge-HD fuer Nebenrollen), 'piper' oder 'edge'.",
    )
    parser.add_argument(
        "--piper-model",
        type=str,
        default=None,
        help="Pfad zur lokalen Piper .onnx Sprachmodell-Datei.",
    )
    parser.add_argument(
        "--edge-voice",
        type=str,
        default="de-DE-ConradNeural",
        help="Edge-TTS Stimme (z. B. de-DE-ConradNeural oder de-DE-KatjaNeural).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port für den Web-Kamera-Server (Standard: 8000).",
    )
    parser.add_argument(
        "--ssl",
        action="store_true",
        help="HTTPS mit lokalem Zertifikat aktivieren (nötig für Handy-Kamera im LAN).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Einfache grafische Oberflaeche (1-Klick-Starter) oeffnen.",
    )
    parser.add_argument(
        "--no-speaker-detection",
        action="store_true",
        help="Automatische GTA Sprecher-Erkennung ('Name: Text') deaktivieren.",
    )
    parser.add_argument(
        "--no-pitch-detection",
        action="store_true",
        help="Stimm-Erkennung (Pitch/F0) aus dem Spielton deaktivieren.",
    )
    parser.add_argument(
        "--no-audio-ducking",
        action="store_true",
        help="Automatisches Leiserregeln des Spieltons (Audio-Ducking) deaktivieren.",
    )
    parser.add_argument(
        "--duck-level",
        type=float,
        default=0.25,
        help="Ziel-Lautstaerke (0.0-1.0) fuer das Spiel waehrend des Vorlesens (Standard: 0.25).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Piper-Sprechtempo (length_scale: <1.0 schneller, >1.0 langsamer; Standard: 0.92).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Ausführliches Debug-Logging aktivieren.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.gui:
        from app.gui import launch_gui

        launch_gui()
        return 0

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = AppConfig(
        mode=args.mode,
        speaker_detection=not args.no_speaker_detection,
        debug=args.debug,
    )
    profile = apply_profile(config, args.profile)
    if args.fps is not None:
        config.fps = args.fps
    if args.no_speaker_detection:
        config.speaker_detection = False
    if args.no_pitch_detection:
        config.pitch_detection = False
    if args.no_audio_ducking:
        config.audio_ducking = False
    config.duck_level = max(0.0, min(1.0, args.duck_level))
    if args.speed is not None:
        config.tts.piper_length_scale = max(0.5, min(1.5, args.speed))
    config.ocr.engine = args.ocr
    config.tts.engine = args.tts
    config.tts.edge_voice = args.edge_voice
    if args.piper_model:
        config.tts.piper_model_path = args.piper_model
    config.web.port = args.port
    config.web.use_ssl = args.ssl

    pipeline = SubtitlePipeline(config)

    if args.mode == "screen":
        source = ScreenCaptureInput(
            config,
            pipeline,
            select_roi=args.select_roi,
            use_profile_roi=(profile.relative_roi is not None),
        )
    else:
        source = WebCameraInput(config, pipeline)

    source.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
