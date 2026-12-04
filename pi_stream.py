"""Read fruitpi's Flask MJPEG stream. Run this file for a Pi-only viewer."""
import os
import threading
from http.client import HTTPException
from urllib.request import build_opener, ProxyHandler

if __name__ == "__main__":
    from project_python import use_project_python
    use_project_python(__file__)

import cv2
import numpy as np


STREAM_URL = os.environ.get("PI_STREAM_URL", "http://fruitpi:8080/stream")


def jpeg_parts(response):
    boundary = response.headers.get_boundary()
    if not boundary or response.headers.get_content_type() != "multipart/x-mixed-replace":
        raise ValueError("Expected MJPEG at /stream")
    # fruitpi uses cv2.imencode JPEGs without Content-Length. Its JPEG end
    # marker arrives before the next multipart boundary, even during a stall.
    buffer = bytearray()
    while True:
        chunk = response.read1(16384)
        if not chunk:
            raise EOFError("Stream closed")
        buffer.extend(chunk)
        while True:
            start = buffer.find(b"\xff\xd8")
            if start < 0:
                break
            end = buffer.find(b"\xff\xd9", start + 2)
            if end < 0:
                break
            jpg = bytes(buffer[start:end + 2])
            del buffer[:end + 2]
            yield jpg
        if len(buffer) > 4 * 1024 * 1024:
            raise ValueError("Invalid MJPEG frame")


class PiStream:
    def __init__(self, url=STREAM_URL):
        self.url = url
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame = None
        self.status = "Connecting to Pi..."
        self.thread = threading.Thread(target=self._run, name="Pi camera", daemon=True)
        self.thread.start()

    def _run(self):
        # Local camera traffic should not pass through a desktop HTTP proxy.
        opener = build_opener(ProxyHandler({}))
        while not self.stop_event.is_set():
            try:
                with opener.open(self.url, timeout=4) as response:
                    for jpg in jpeg_parts(response):
                        if self.stop_event.is_set():
                            return
                        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise ValueError("Invalid camera JPEG")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        h, w = rgb.shape[:2]
                        frame = (rgb.tobytes(), (w, h))
                        with self.lock:
                            self.frame, self.status = frame, "Live"
            except (OSError, EOFError, ValueError, HTTPException, cv2.error) as exc:
                with self.lock:
                    self.frame = None
                    self.status = f"Reconnecting · {exc}"
                self.stop_event.wait(2)

    def stop(self):
        self.stop_event.set()


def view():
    import pygame
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((480, 360))
    pygame.display.set_caption("Raspberry Pi camera")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()
    stream = PiStream()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
            with stream.lock:
                frame, status = stream.frame, stream.status
            if frame is None:
                screen.fill((12, 14, 20))
                screen.blit(font.render(status, True, (230, 230, 240)), (8, 12))
            else:
                pixels, size = frame
                if size != screen.get_size():
                    screen = pygame.display.set_mode(size)
                screen.blit(pygame.image.frombuffer(pixels, size, "RGB"), (0, 0))
            pygame.display.flip()
            clock.tick(30)
    finally:
        stream.stop()
        pygame.quit()


if __name__ == "__main__":
    view()
