# Dubsync – Echtzeit-Untertitel-Vorlesen (Live-Dubbing)

Modulares Python-Tool zum Echtzeit-Auslesen und Vorlesen deutscher Spiel-Untertitel (optimiert für **GTA / Xbox Remote Play**) mit lokaler KI-Sprachausgabe, Sprecher-Erkennung, Spielton-Pitch-Analyse und automatischem Audio-Ducking.

## Features
- **Modus 1 – PC Screen-Capture (`mss`)**:
  - Vorkonfiguriertes Profil **„GTA – Xbox Remote Play“** (automatischer Ausschnitt über der Remote-Play-Leiste, inkl. 21:9/16:9-Unterstützung) sowie interaktive Maus-Auswahl (`roi_config.json`).
  - Schneller **Pixel-Diff-Check** vor der OCR, um unveränderte Frames in `< 0,5 ms` zu überspringen.
- **Modus 2 – Handy-Kamera Web-App (`FastAPI`)**:
  - Lokale HTML/JS-Oberfläche (`getUserMedia`) mit einstellbarer Untertitel-Zone und WebSocket-Streaming (+ HTTP POST Fallback und `--ssl` für LAN-Nutzung).
- **Schnelle lokale OCR (`rapidocr-onnxruntime`)**:
  - Graustufen-Vorverarbeitung (`1.5x` lineares Upscaling), zeilenweise Gruppierung, CJK-/Rauschfilter und Zusammenführen mehrzeiliger Ein-Sprecher-Untertitel.
  - Optional: `easyocr` oder `pytesseract`.
- **Intelligente Deduplizierung (`rapidfuzz` / `difflib`)**:
  - Verhindert doppeltes Vorlesen bei statischen oder leicht flackernden Untertiteln.
- **6 lokale deutsche Stimmen (`piper-tts`) + `edge-tts` Fallback**:
  - Feste `medium`-Stimmen (22,05 kHz) für **Jason** (`de_DE-thorsten-medium`) und **Lucia** (`de_DE-kerstin-medium`), plus weitere lokale Stimmen (`thorsten_emotional-medium`, `mls-medium`, `karlsson-low`, `ramona-low`) für konstante Missions-Charaktere (`speaker_voices.json`).
  - Warm im RAM gehalten (~60–85 ms Synthesezeit) mit sauberer Queue ohne Überlappung.
- **Stimm-Erkennung aus dem Spielton (`pyaudiowpatch`)**:
  - Erkennt über Windows WASAPI Loopback per `numpy`-FFT-Autokorrelation die Grundfrequenz (F0) der englischen Originalstimme (männlich ~75–160 Hz, weiblich ~165–285 Hz), wenn kein Name vor dem Untertitel steht (z. B. `Bae-Lux:` oder Autofahrten).
- **Automatisches Audio-Ducking (`pycaw`)**:
  - Regelt während des Vorlesens die Lautstärke anderer Windows-Audio-Sessions (z. B. Browser/Spiel) automatisch herunter (Standard: 25 %) und stellt sie danach wieder her.
- **Einfache 1-Klick-GUI (`app/gui.py`) & `run.bat`**:
  - Profil-Auswahl, Checkboxen für Sprecher-Erkennung, Pitch-Erkennung & Audio-Ducking sowie Regler für Ducking-Lautstärke und Sprechtempo.

## Schnellstart (Windows)
Doppelklick auf `run.bat` oder im Terminal:

```bat
run.bat
```

Beim ersten Start legt `run.bat` automatisch eine virtuelle Umgebung (`.venv`) an, installiert `requirements.txt` und startet die grafische Oberfläche (`main.py --gui`).

### Lokale Piper-Stimmen
Lege für den Offline-Betrieb die deutschen `.onnx`- und `.onnx.json`-Modelle (z. B. `de_DE-thorsten-medium`, `de_DE-kerstin-medium`, `de_DE-thorsten_emotional-medium`, `de_DE-mls-medium`, `de_DE-karlsson-low`, `de_DE-ramona-low` aus [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)) in den Ordner `models/`. Ohne lokale Modelle nutzt `--tts auto` automatisch `edge-tts`.

### CLI-Beispiele
```bat
python main.py --mode screen --profile gta-remote-play
python main.py --mode screen --select-roi
python main.py --mode web --ssl --port 8000
python main.py --mode screen --duck-level 0.25 --speed 0.92
```

## Verwendete Open-Source-Projekte & Inspirationen
Dieses Projekt baut auf folgenden Open-Source-Bibliotheken und GitHub-Projekten auf bzw. wurde durch deren Konzepte inspiriert:
- [rhasspy/piper](https://github.com/rhasspy/piper) (`piper-tts` / `rhasspy/piper-voices`) – Schnelle lokale neuronale Sprachsynthese.
- [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR) (`rapidocr-onnxruntime`) – Schnelle lokale CPU-OCR.
- [rany2/edge-tts](https://github.com/rany2/edge-tts) – Online-Fallback mit deutschen Neural-Stimmen.
- [AndreMiras/pycaw](https://github.com/AndreMiras/pycaw) – Windows Core Audio (`ISimpleAudioVolume`) für Per-App Audio-Ducking.
- [s0d3s/PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) – Windows WASAPI Loopback für Echtzeit-Pitch-Erkennung (F0).
- [maxbachmann/RapidFuzz](https://github.com/maxbachmann/RapidFuzz) – Schnelle Fuzzy-Deduplizierung von Untertiteln.
- [keremss7/lingolay](https://github.com/keremss7/lingolay) & [yusufkaanklc/livedub](https://github.com/yusufkaanklc/livedub) – Architektonische Inspiration für Echtzeit-Spiel-Dubbing, Audio-Ducking und Pitch-basierte Stimmerkennung.
