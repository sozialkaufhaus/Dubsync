"""Mode 2: FastAPI server for mobile camera subtitle streaming (WebSocket + POST)."""

from __future__ import annotations

import asyncio
import base64
import logging
import socket
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from app.config import AppConfig
from app.inputs.base import BaseInput
from app.pipeline import SubtitlePipeline

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode JPEG/PNG bytes into a BGR numpy array."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def get_local_ip() -> str:
    """Best-effort LAN IP address for displaying mobile connection URL."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def ensure_self_signed_cert(cert_dir: Path) -> tuple[Path, Path]:
    """Generate a self-signed TLS cert/key for mobile getUserMedia over LAN."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path

    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    local_ip = get_local_ip()
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Dubsync Local")])
    now = datetime.datetime.now(datetime.timezone.utc)
    san = x509.SubjectAlternativeName(
        [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            x509.IPAddress(ipaddress.ip_address(local_ip)),
        ]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(san, critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    logger.info("Generated self-signed TLS certificate in %s", cert_dir)
    return cert_path, key_path


def create_web_app(pipeline: SubtitlePipeline) -> FastAPI:
    """Build the FastAPI application wired to the given SubtitlePipeline."""
    app = FastAPI(title="Dubsync Mobile Camera Server", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "last_spoken": pipeline.last_spoken_text})

    @app.post("/api/frame")
    async def upload_frame(file: UploadFile = File(...)) -> JSONResponse:
        raw_bytes = await file.read()
        img = decode_image_bytes(raw_bytes)
        if img is None:
            return JSONResponse({"error": "Invalid image"}, status_code=400)

        result = await asyncio.to_thread(pipeline.process_frame, img)
        return JSONResponse(
            {
                "raw_text": result.raw_text,
                "spoken_text": result.spoken_text,
                "confidence": round(result.confidence, 3),
            }
        )

    @app.websocket("/ws/frames")
    async def websocket_frames(websocket: WebSocket) -> None:
        await websocket.accept()
        logger.info("Mobile camera client connected via WebSocket.")
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                frame_bytes: bytes | None = message.get("bytes")
                if frame_bytes is None and message.get("text"):
                    text_payload = message["text"]
                    if "," in text_payload:
                        text_payload = text_payload.split(",", 1)[1]
                    frame_bytes = base64.b64decode(text_payload)

                if not frame_bytes:
                    continue

                img = decode_image_bytes(frame_bytes)
                if img is None:
                    continue

                result = await asyncio.to_thread(pipeline.process_frame, img)
                await websocket.send_json(
                    {
                        "raw_text": result.raw_text,
                        "spoken_text": result.spoken_text,
                        "confidence": round(result.confidence, 3),
                    }
                )
        except WebSocketDisconnect:
            logger.info("Mobile camera client disconnected.")
        except Exception as exc:
            logger.warning("WebSocket error: %s", exc)

    return app


class WebCameraInput(BaseInput):
    """Runs the FastAPI server for mobile camera subtitle streaming."""

    def __init__(self, config: AppConfig, pipeline: SubtitlePipeline) -> None:
        self.config = config
        self.pipeline = pipeline
        self.app = create_web_app(pipeline)

    def run(self) -> None:
        local_ip = get_local_ip()
        scheme = "https" if self.config.web.use_ssl else "http"
        logger.info(
            "Starting Web Camera server at %s://%s:%d (or %s://localhost:%d)",
            scheme,
            local_ip,
            self.config.web.port,
            scheme,
            self.config.web.port,
        )

        ssl_kwargs: dict[str, str] = {}
        if self.config.web.use_ssl:
            cert_path, key_path = ensure_self_signed_cert(self.config.web.cert_dir)
            ssl_kwargs["ssl_certfile"] = str(cert_path)
            ssl_kwargs["ssl_keyfile"] = str(key_path)

        self.pipeline.start()
        try:
            uvicorn.run(
                self.app,
                host=self.config.web.host,
                port=self.config.web.port,
                log_level="info" if self.config.debug else "warning",
                **ssl_kwargs,
            )
        finally:
            self.pipeline.stop()
