# Dubsync – Echtzeit-Untertitel-Vorlesen (Live-Dubbing)

Modulares Python-Tool zum Echtzeit-Auslesen und Vorlesen deutscher Spiel-Untertitel (z. B. GTA VI auf Xbox).

## Features
- **Modus 1 – PC Screen-Capture (`mss`)**: Interaktive Auswahl des Untertitel-Bereichs (Bounding Box) für Xbox Remote Play / Capture Card.
- **Modus 2 – Handy-Kamera Web-App (`FastAPI`)**: Lokale HTML/JS-Seite mit `getUserMedia`, einstellbarer Untertitel-Zone und WebSocket-Streaming (+ HTTP POST Fallback).
- **Schnelle lokale OCR**: `rapidocr-onnxruntime` (Standard), optional `easyocr` oder `pytesseract`.
- **Intelligente Deduplizierung**: `rapidfuzz` (mit `difflib`-Fallback) verhindert doppeltes Vorlesen bei statischen oder leicht flackernden Untertiteln.
- **Natürliches deutsches TTS mit Queue**: `piper-tts` (offline, falls `.onnx`-Modell unter `models/` liegt) oder `edge-tts` als schnelles Fallback; Audio-Queue verhindert Überlappungen.
- **Erweiterbar**: Hook-Schnittstelle in `app/extensions/hooks.py` für Audio-Ducking oder Speaker-Detection.

## Schnellstart (Windows)
Doppelklick auf `run.bat` oder im Terminal:

```bat
run.bat
```

Beim ersten Start wird automatisch eine `.venv` erstellt und `requirements.txt` installiert.

### Optional: Lokales Piper-TTS-Modell
Für komplett Offline-TTS lege ein deutsches Piper-Modell (z. B. `de_DE-thorsten-medium.onnx` + `.onnx.json`) in `models/` ab. Ohne lokales Modell nutzt `--tts auto` automatisch `edge-tts`.

### Hinweis zur Handy-Kamera (Modus 2)
Moderne Smartphone-Browser erlauben `getUserMedia` über eine LAN-IP meist nur über **HTTPS**. Starte dazu Modus 4 in `run.bat` (oder `python main.py --mode web --ssl`) und akzeptiere das lokale Zertifikat einmalig im Handy-Browser.
