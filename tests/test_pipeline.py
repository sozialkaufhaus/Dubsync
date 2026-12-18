"""Unit tests for Dubsync deduplication, pipeline, and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.config import AppConfig, DedupConfig
from app.dedup.text_dedup import SubtitleDeduplicator
from app.extensions.hooks import SpeechMetadata
from app.extensions.speaker_detector import FEMALE_VOICES, MALE_VOICES, SpeakerDetectorHook
from app.inputs.web_camera import create_web_app
from app.ocr.base import BaseOCR, OCRResult
from app.pipeline import SubtitlePipeline
from app.tts.base import BaseTTS, SynthesizedAudio


class FakeOCR(BaseOCR):
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self._idx = 0

    def extract_text(self, image: np.ndarray) -> OCRResult:
        if self._idx >= len(self._texts):
            return OCRResult(text="", confidence=0.0)
        txt = self._texts[self._idx]
        self._idx += 1
        return OCRResult(text=txt, confidence=0.95)


class FakeTTS(BaseTTS):
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text: str, voice_override: str | None = None) -> SynthesizedAudio:
        self.spoken.append(text)
        return SynthesizedAudio(data=b"", audio_format="wav")


def test_dedup_skips_similar_subtitles_and_noise() -> None:
    dedup = SubtitleDeduplicator(DedupConfig(similarity_threshold=82.0, min_chars=3, cooldown_seconds=10.0))

    assert dedup.should_speak("..", now=1.0) is None
    assert dedup.should_speak("Hey, steig ins Auto!", now=2.0) == "Hey, steig ins Auto!"
    # Minor OCR flicker should be ignored
    assert dedup.should_speak("Hey, steig ins Aut0!", now=2.5) is None
    # Different subtitle should be spoken
    assert dedup.should_speak("Wir müssen hier schnell weg.", now=3.0) == "Wir müssen hier schnell weg."
    # Same subtitle after cooldown should be allowed again
    assert dedup.should_speak("Hey, steig ins Auto!", now=15.0) == "Hey, steig ins Auto!"


def test_dedup_stability_frames() -> None:
    dedup = SubtitleDeduplicator(DedupConfig(stability_frames=2))
    assert dedup.should_speak("Achtung, Polizei!", now=1.0) is None
    assert dedup.should_speak("Achtung, Polizei!", now=1.3) == "Achtung, Polizei!"


def test_pipeline_processes_frames_and_calls_hooks() -> None:
    events: list[str] = []

    class RecordingHook:
        def on_text_detected(self, text: str) -> SpeechMetadata:
            events.append(f"detected:{text}")
            return SpeechMetadata(text=text)

        def on_speech_start(self, meta: SpeechMetadata) -> None:
            events.append(f"start:{meta.text}")

        def on_speech_end(self, meta: SpeechMetadata) -> None:
            events.append(f"end:{meta.text}")

    # Disable pixel-diff in unit test with identical dummy frames so OCR runs each call
    cfg = AppConfig(pixel_diff_threshold=0.0)
    fake_ocr = FakeOCR(["Hallo Lucia!", "Hallo Lucia!", "Los geht's!"])
    fake_tts = FakeTTS()
    pipeline = SubtitlePipeline(cfg, ocr_engine=fake_ocr, tts_engine=fake_tts, hooks=[RecordingHook()])

    dummy_frame = np.zeros((40, 120, 3), dtype=np.uint8)
    r1 = pipeline.process_frame(dummy_frame)
    r2 = pipeline.process_frame(dummy_frame)
    r3 = pipeline.process_frame(dummy_frame)

    assert r1.spoken_text == "Hallo Lucia!"
    assert r2.spoken_text is None
    assert r3.spoken_text == "Los geht's!"
    assert events == ["detected:Hallo Lucia!", "detected:Los geht's!"]


def test_web_app_health_and_post_frame() -> None:
    import cv2

    cfg = AppConfig()
    pipeline = SubtitlePipeline(
        cfg,
        ocr_engine=FakeOCR(["Willkommen in Vice City"]),
        tts_engine=FakeTTS(),
    )
    app = create_web_app(pipeline)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Dubsync" in index_resp.text

    img = np.zeros((40, 120, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok

    resp = client.post("/api/frame", files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["spoken_text"] == "Willkommen in Vice City"


def test_speaker_detector_assigns_distinct_voices_and_strips_prefix() -> None:
    detector = SpeakerDetectorHook(strip_prefix=True, registry_path=None)

    lucia = detector.on_text_detected("Lucia: Wir müssen hier schnell weg!")
    jason = detector.on_text_detected("Jason: Steig ins Auto!")
    cop = detector.on_text_detected("[Polizist]: Stehen bleiben!")
    lucia_again = detector.on_text_detected("Lucia: Gib Gas!")
    plain = detector.on_text_detected("Keine Panik.")

    assert lucia.text == "Wir müssen hier schnell weg!"
    assert lucia.speaker_id == "Lucia"
    assert lucia.voice_override == "de-DE-KatjaNeural"

    assert jason.text == "Steig ins Auto!"
    assert jason.speaker_id == "Jason"
    assert jason.voice_override == "de-DE-ConradNeural"

    # Unknown speakers defer voice_override to AudioPitchHook (or fallback)
    assert cop.text == "Stehen bleiben!"
    assert cop.speaker_id == "Polizist"
    assert cop.voice_override is None
    assert detector.get_voice_for_speaker("Polizist") in MALE_VOICES

    assert lucia_again.voice_override == lucia.voice_override
    assert plain.text == "Keine Panik."
    assert plain.voice_override is None

    # Apostrophe speaker name like Dre'Quan from GTA Remote Play screenshot
    drequan = detector.on_text_detected("Dre'Quan: Hör zu, die Girls wollen nur zum Heli.")
    assert drequan.speaker_id == "Dre'Quan"
    assert drequan.text == "Hör zu, die Girls wollen nur zum Heli."
    assert detector.get_voice_for_speaker("Dre'Quan") in MALE_VOICES


def test_multiline_gta_dialogue_and_profile() -> None:
    from app.profiles import apply_profile

    class MultiLineOCR(BaseOCR):
        def extract_text(self, image: np.ndarray) -> OCRResult:
            return OCRResult(
                text="Dre'Quan: Hör zu! Jason: Da, er redet.",
                confidence=0.95,
                lines=["Dre'Quan: Hör zu!", "Jason: Da, er redet."],
            )

    cfg = AppConfig(pixel_diff_threshold=0.0)
    profile = apply_profile(cfg, "gta-remote-play")
    assert profile.key == "gta-remote-play"
    assert cfg.speaker_detection is True
    assert cfg.fps == 5.0

    pipeline = SubtitlePipeline(cfg, ocr_engine=MultiLineOCR(cfg.ocr), tts_engine=FakeTTS())
    dummy = np.zeros((40, 120, 3), dtype=np.uint8)
    res = pipeline.process_frame(dummy)
    assert res.spoken_text == "Hör zu! | Da, er redet."
    # Second identical frame should be completely deduplicated
    res2 = pipeline.process_frame(dummy)
    assert res2.spoken_text is None


def test_pixel_diff_skips_unchanged_frames_and_lucia_ocr_variant() -> None:
    from app.ocr.base import preprocess_subtitle_image

    call_count = 0

    class CountingOCR(BaseOCR):
        def extract_text(self, image: np.ndarray) -> OCRResult:
            nonlocal call_count
            call_count += 1
            return OCRResult(text="Luc1a: Schnell!", confidence=0.95, lines=["Luc1a: Schnell!"])

    cfg = AppConfig(pixel_diff_threshold=2.0)
    pipeline = SubtitlePipeline(cfg, ocr_engine=CountingOCR(cfg.ocr), tts_engine=FakeTTS())

    frame = np.zeros((60, 200, 3), dtype=np.uint8)
    frame[20:40, 30:170] = 255

    r1 = pipeline.process_frame(frame)
    r2 = pipeline.process_frame(frame.copy())  # Identical -> skipped by pixel-diff

    assert call_count == 1
    assert r1.spoken_text == "Schnell!"
    assert r2.skipped_diff is True
    assert r2.spoken_text is None

    # Verify Luc1a still maps to Lucia's pinned female voice
    detector = SpeakerDetectorHook(strip_prefix=True, registry_path=None)
    meta = detector.on_text_detected("Luc1a: Alles klar!")
    assert meta.voice_override == "de-DE-KatjaNeural"

    # Verify fast grayscale threshold preprocessing returns 2D binary image
    thresh = preprocess_subtitle_image(frame, upscale_factor=1.0, mode="threshold", threshold_value=165)
    assert thresh.ndim == 2
    assert set(np.unique(thresh).tolist()).issubset({0, 255})

    # Verify non-Latin / CJK hallucination filter
    from app.ocr.rapidocr_engine import _is_plausible_german_text

    assert _is_plausible_german_text("Das Setup muss stimmen.") is True
    assert _is_plausible_german_text("整：") is False
    assert _is_plausible_german_text("...") is False


def test_wrapped_two_line_single_speaker_merges_into_one_utterance() -> None:
    class WrappedOCR(BaseOCR):
        def extract_text(self, image: np.ndarray) -> OCRResult:
            return OCRResult(
                text="Dre'Quan: Jay hat so einen schon mindestens zweimal geflogen, also chillt.",
                confidence=0.95,
                lines=[
                    "Dre'Quan: Jay hat so einen schon mindestens",
                    "zweimal geflogen, also chillt.",
                ],
            )

    cfg = AppConfig(pixel_diff_threshold=0.0)
    pipeline = SubtitlePipeline(cfg, ocr_engine=WrappedOCR(cfg.ocr), tts_engine=FakeTTS())
    dummy = np.zeros((40, 120, 3), dtype=np.uint8)
    res = pipeline.process_frame(dummy)
    assert res.spoken_text == "Jay hat so einen schon mindestens zweimal geflogen, also chillt."


def test_audio_pitch_detection_and_hook_fallback() -> None:
    from app.extensions.audio_pitch import (
        DEFAULT_FEMALE_VOICE,
        DEFAULT_MALE_VOICE,
        AudioPitchHook,
        classify_gender_from_pitch,
        estimate_pitch_hz,
    )

    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)

    # Synthetic 115 Hz male voice (fundamental + 2nd harmonic)
    male_wave = 0.4 * np.sin(2 * np.pi * 115.0 * t) + 0.15 * np.sin(2 * np.pi * 230.0 * t)
    f0_male = estimate_pitch_hz(male_wave, sr)
    assert f0_male is not None and 105.0 <= f0_male <= 125.0
    assert classify_gender_from_pitch(f0_male) == "male"

    # Synthetic 210 Hz female voice
    female_wave = 0.4 * np.sin(2 * np.pi * 210.0 * t) + 0.15 * np.sin(2 * np.pi * 420.0 * t)
    f0_female = estimate_pitch_hz(female_wave, sr)
    assert f0_female is not None and 195.0 <= f0_female <= 225.0
    assert classify_gender_from_pitch(f0_female) == "female"

    # Hook enriches metadata when no Name: prefix exists, and respects existing voice_override
    hook = AudioPitchHook()
    hook._sample_rate = sr
    hook._append_samples(female_wave)

    no_name_meta = hook.enrich_metadata(SpeechMetadata(text="Pass auf, Polizei!"))
    assert no_name_meta.voice_override == DEFAULT_FEMALE_VOICE

    named_meta = hook.enrich_metadata(SpeechMetadata(text="Steig ein!", voice_override=DEFAULT_MALE_VOICE))
    assert named_meta.voice_override == DEFAULT_MALE_VOICE

    # Pinned GTA VI characters from gta.fandom.com/wiki/Characters_in_GTA_VI
    speaker_hook = SpeakerDetectorHook(strip_prefix=True, registry_path=None)
    assert speaker_hook.on_text_detected("Bae-Luxe: Komm mit!").voice_override == "de-DE-AmalaNeural"
    assert speaker_hook.on_text_detected("Roxy: Klar!").voice_override == "de-DE-TanjaNeural"
    assert speaker_hook.on_text_detected("Cal Hampton: Alles ruhig.").voice_override == "de-AT-JonasNeural"
    assert speaker_hook.on_text_detected("Brian Heder: Los!").voice_override == "de-DE-ChristophNeural"
    assert speaker_hook.on_text_detected("Raul Bautista: Bereit.").voice_override == "de-DE-FlorianMultilingualNeural"

    # Unknown name 'Wachmann' with 210 Hz female game voice gets assigned & persisted a female voice
    guard_meta = speaker_hook.on_text_detected("Wachmann: Komm mit!")
    assert guard_meta.voice_override is None
    enriched = hook.enrich_metadata(guard_meta, speaker_hook=speaker_hook)
    assert enriched.voice_override in FEMALE_VOICES
    # Next time Wachmann speaks, the same female voice is reused without needing pitch
    guard_again = speaker_hook.on_text_detected("Wachmann: Beeil dich!")
    assert guard_again.voice_override == enriched.voice_override


def test_audio_ducker_hook_ducks_and_restores_other_sessions(monkeypatch) -> None:
    import sys
    import types
    from app.extensions.audio_ducking import AudioDuckerHook

    class FakeVol:
        def __init__(self, initial: float) -> None:
            self.level = initial

        def GetMasterVolume(self) -> float:
            return self.level

        def SetMasterVolume(self, val: float, _ctx: object) -> None:
            self.level = val

    class FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

    class FakeCtl:
        def __init__(self, vol: FakeVol) -> None:
            self._vol = vol

        def QueryInterface(self, _iface: object) -> FakeVol:
            return self._vol

    class FakeSession:
        def __init__(self, pid: int, vol: FakeVol) -> None:
            self.Process = FakeProc(pid)
            self._ctl = FakeCtl(vol)

    fake_comtypes = types.SimpleNamespace(CoInitialize=lambda: None)
    fake_pycaw_mod = types.SimpleNamespace(
        AudioUtilities=types.SimpleNamespace(GetAllSessions=lambda: []),
        ISimpleAudioVolume=object(),
    )
    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)
    monkeypatch.setitem(sys.modules, "pycaw", types.SimpleNamespace(pycaw=fake_pycaw_mod))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake_pycaw_mod)

    game_vol = FakeVol(0.8)
    ducker = AudioDuckerHook(duck_level=0.25, enabled=True)
    monkeypatch.setattr(ducker, "_get_sessions", lambda: [FakeSession(99999, game_vol)])

    meta = SpeechMetadata(text="Los geht's!")
    ducker.on_speech_start(meta)
    assert game_vol.level == 0.25

    ducker.on_speech_end(meta)
    assert game_vol.level == 0.8


def test_hud_noise_partial_tail_and_eszett_fixes() -> None:
    from app.ocr.rapidocr_engine import _fix_german_ocr_artifacts

    assert _fix_german_ocr_artifacts("Mann, der ganze StraBenscheiB ist kindisch.") == (
        "Mann, der ganze Straßenscheiß ist kindisch."
    )

    dedup = SubtitleDeduplicator(DedupConfig(similarity_threshold=76.0, cooldown_seconds=12.0))
    # License plates and ALL-CAPS HUD labels should be ignored
    assert dedup.should_speak("REICHWEITE", now=1.0) is None
    assert dedup.should_speak("GL9520C", now=1.1) is None

    # Full line spoken, then scrolled tail fragment should be skipped
    full = "Die fangen doch den Scheiß an. Wenn die nix anfangen, dann war jetzt nix."
    assert dedup.should_speak(full, now=2.0) == full
    assert dedup.should_speak("dann war jetzt nix.", now=3.5) is None

    # Dre'Ouan (OCR typo for Dre'Quan) should be pinned male
    detector = SpeakerDetectorHook(strip_prefix=True, registry_path=None)
    assert detector.on_text_detected("Dre'Ouan: Yo! Yo! Yo!").voice_override == "de-DE-KillianNeural"


def test_tts_queue_presynthesizes_all_lines_with_adaptive_speed() -> None:
    import time
    from app.config import TTSConfig
    from app.tts.queue_player import TTSQueuePlayer

    calls: list[tuple[str, float]] = []

    class RecordingTTS(BaseTTS):
        def synthesize(
            self,
            text: str,
            voice_override: str | None = None,
            speed_boost: float = 1.0,
        ) -> SynthesizedAudio:
            calls.append((text, speed_boost))
            return SynthesizedAudio(data=b"", audio_format="wav")

    cfg = TTSConfig(max_queue_size=6, drop_oldest_on_full=False, interrupt_on_new=False)
    player = TTSQueuePlayer(RecordingTTS(cfg), cfg)
    player.start()
    try:
        player.enqueue(SpeechMetadata(text="Satz eins."))
        player.enqueue(SpeechMetadata(text="Satz zwei."))
        player.enqueue(SpeechMetadata(text="Satz drei."))
        deadline = time.monotonic() + 2.0
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        player.stop()

    assert [t for t, _ in calls] == ["Satz eins.", "Satz zwei.", "Satz drei."]
    assert calls[0][1] == 1.0
    assert calls[-1][1] >= 1.1
