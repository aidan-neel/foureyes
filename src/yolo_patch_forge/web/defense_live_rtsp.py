"""RTSP live camera capture with strict URL validation and credential redaction."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from pydantic import BaseModel

from yolo_patch_forge.web.gpu import UnavailableError

CAPTURE_OPTIONS = "rtsp_transport;tcp|stimeout;5000000"


class RtspError(ValueError):
    """Invalid RTSP URL or request."""


class RtspStatus(BaseModel):
    active: bool = False
    url_redacted: str | None = None
    frame_count: int = 0
    error: str | None = None


class RtspStartRequest(BaseModel):
    url: str


def validate_rtsp_url(raw: str) -> str:
    if not isinstance(raw, str):
        raise RtspError("RTSP URL must be a string")
    url = raw.strip()
    if not url:
        raise RtspError("RTSP URL is empty")
    if len(url) > 512:
        raise RtspError("RTSP URL is longer than 512 characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise RtspError("RTSP URL contains control characters")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("rtsp", "rtsps"):
        raise RtspError("RTSP URL must use the rtsp:// or rtsps:// scheme")
    if not parsed.hostname:
        raise RtspError("RTSP URL must include a hostname")
    return url


def redact_rtsp_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.username is None and parsed.password is None:
        return url
    host_part = parsed.netloc.rsplit("@", 1)[-1]
    return parsed._replace(netloc=f"***@{host_part}").geturl()


def _open_capture(url: str) -> Any:
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", CAPTURE_OPTIONS)
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    with contextlib.suppress(Exception):
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class RtspStreamManager:
    """Reads one RTSP stream in a daemon thread and keeps only its latest RGB frame."""

    def __init__(
        self,
        capture_factory: Callable[[str], Any] | None = None,
        *,
        idle_timeout_s: float = 60.0,
    ) -> None:
        self._capture_factory = capture_factory or _open_capture
        self._idle_timeout_s = idle_timeout_s
        self._lock = threading.RLock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._capture: Any = None
        self._frame: np.ndarray | None = None
        self._frame_count = 0
        self._frame_seq = 0
        self._capture_ms = 0.0
        self._url_redacted: str | None = None
        self._error: str | None = None
        self._active = False
        self._last_access = 0.0
        self._frame_ready = threading.Event()

    @staticmethod
    def _release(capture: Any) -> None:
        if capture is not None:
            with contextlib.suppress(Exception):
                capture.release()

    def start(self, url: str, *, connect_timeout_s: float = 5.0) -> RtspStatus:
        validated = validate_rtsp_url(url)
        self.stop()
        try:
            capture = self._capture_factory(validated)
        except Exception as error:
            with self._lock:
                self._error = f"could not open RTSP stream: {error}"
            raise UnavailableError(f"could not open RTSP stream: {error}") from error
        opened = getattr(capture, "isOpened", None)
        if capture is None or (callable(opened) and not opened()):
            self._release(capture)
            message = "could not open RTSP stream"
            with self._lock:
                self._error = message
            raise UnavailableError(message)
        stop_event = threading.Event()
        with self._lock:
            self._stop_event = stop_event
            self._capture = capture
            self._frame = None
            self._frame_count = 0
            self._url_redacted = redact_rtsp_url(validated)
            self._error = None
            self._active = True
            self._last_access = time.monotonic()
            self._frame_ready = threading.Event()
            ready = self._frame_ready
            thread = threading.Thread(
                target=self._read_loop,
                args=(capture, stop_event, ready),
                name="defense-live-rtsp",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        if not ready.wait(connect_timeout_s):
            self.stop()
            raise UnavailableError(f"RTSP stream produced no frame within {connect_timeout_s:g}s")
        with self._lock:
            failed = not self._active or self._frame is None
            message = self._error or "RTSP stream did not produce a frame"
        if failed:
            self.stop()
            raise UnavailableError(message)
        return self.status()

    def _read_loop(self, capture: Any, stop_event: threading.Event, ready: threading.Event) -> None:
        error: str | None = None
        try:
            while not stop_event.is_set():
                if time.monotonic() - self._last_access >= self._idle_timeout_s:
                    error = "RTSP stream stopped after idle timeout"
                    break
                ok, frame = capture.read()
                if stop_event.is_set():
                    break
                if not ok or frame is None:
                    error = "RTSP stream ended or returned no frame"
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                captured_ms = time.monotonic() * 1000.0
                with self._lock:
                    if self._stop_event is not stop_event:
                        break
                    self._frame = rgb
                    self._frame_count += 1
                    self._frame_seq += 1
                    self._capture_ms = captured_ms
                    self._error = None
                ready.set()
        except Exception as exc:
            if not stop_event.is_set():
                error = f"RTSP stream failed: {exc}"
        finally:
            with self._lock:
                if self._stop_event is stop_event:
                    self._active = False
                    if error:
                        self._error = error
                    if self._capture is capture:
                        self._capture = None
                    if self._thread is threading.current_thread():
                        self._thread = None
            self._release(capture)
            ready.set()

    def latest_frame(self) -> np.ndarray:
        return self.latest_frame_meta()[0]

    def latest_frame_meta(self) -> tuple[np.ndarray, int, float]:
        """Return `(rgb, seq, capture_ms)` atomically; `seq` only advances on a fresh decode."""
        with self._lock:
            if not self._active or self._frame is None:
                raise UnavailableError(self._error or "no RTSP stream is active")
            self._last_access = time.monotonic()
            return self._frame.copy(), self._frame_seq, self._capture_ms

    def stop(self) -> bool:
        with self._lock:
            thread = self._thread
            capture = self._capture
            stop_event = self._stop_event
            was_active = self._active or thread is not None or capture is not None
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(2.0)
        with self._lock:
            self._active = False
            self._frame = None
            self._frame_count = 0
            self._url_redacted = None
            self._error = None
            self._capture = None
            self._thread = None
            self._stop_event = None
        self._release(capture)
        return was_active

    def status(self) -> RtspStatus:
        with self._lock:
            return RtspStatus(
                active=self._active,
                url_redacted=self._url_redacted,
                frame_count=self._frame_count,
                error=self._error,
            )
