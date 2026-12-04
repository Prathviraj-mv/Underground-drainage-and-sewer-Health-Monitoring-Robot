"""USB camera, depth and continuous stepper pan control."""
import os
from project_python import use_project_python


if __name__ == "__main__":
    use_project_python(__file__)

import queue
import math
import threading
import time
import pygame

import cv2
import numpy as np
import serial
from serial.tools import list_ports
import arm_ik
from inspection_detector import InspectionDetector
from pi_stream import PiStream


class SerialLink:
    """Serial I/O stays off the UI and camera threads; ACK failures close the link."""

    def __init__(self):
        self.events = queue.Queue()
        self.commands = queue.Queue(maxsize=100)
        self.stop_event = threading.Event()
        self.thread = None
        self.ready = False

    def connect(self, port):
        if self.thread and self.thread.is_alive():
            raise RuntimeError("Disconnect the current port first.")
        self.stop_event.clear()
        self.commands = queue.Queue(maxsize=100)
        self.thread = threading.Thread(target=self._run, args=(port,), daemon=True)
        self.thread.start()

    def send(self, command):
        if self.ready:
            try:
                self.commands.put_nowait(command)
            except queue.Full:
                self.events.put("FAULT Command queue full; disconnecting")
                self.stop_event.set()

    def disconnect(self):
        self.ready = False
        self.stop_event.set()

    def _run(self, port):
        connection = None
        pending = {}
        counter = 0
        buffer = bytearray()
        try:
            self.events.put("INFO Opening port; waiting for Arduino reset...")
            connection = serial.Serial(port, 115200, timeout=0, write_timeout=0.2)
            # Uno typically resets on open. Keep controls locked while it boots.
            if self.stop_event.wait(2):
                return
            connection.reset_input_buffer()
            # Only enable the panel after the combined firmware answers.
            connection.write(b"1 HELLO6\n")
            counter = 1
            pending[1] = time.monotonic()
            handshake = False
            while not self.stop_event.wait(0.01):
                incoming = connection.read(min(connection.in_waiting, 4096))
                buffer.extend(incoming)
                if len(buffer) > 8192:
                    raise RuntimeError("Oversized serial response")
                while b"\n" in buffer:
                    line, _, remainder = buffer.partition(b"\n")
                    buffer = bytearray(remainder)
                    text = line.decode("ascii", errors="replace").strip()
                    if text.startswith(("ACK ", "ERR ")):
                        parts = text.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            ack_id = int(parts[1])
                            matched = pending.pop(ack_id, None)
                            if ack_id == 1 and matched is not None and text.startswith("ERR "):
                                raise RuntimeError("Upload the latest camera_mount.ino to the Uno")
                            if ack_id == 1 and matched is not None and text == "ACK 1":
                                handshake = True
                                self.ready = True
                                self.events.put("INFO Connected. Hold an arrow key to rotate.")
                    elif text.startswith("READY") and handshake:
                        raise RuntimeError("Arduino restarted; reconnect before moving")
                    self.events.put(text)
                now = time.monotonic()
                if any(now - sent > 1.5 for sent in pending.values()):
                    raise RuntimeError("Arduino acknowledgement timed out")
                # Limit in-flight messages so serial traffic stays bounded.
                if handshake and len(pending) < 4:
                    try:
                        command = self.commands.get_nowait()
                    except queue.Empty:
                        continue
                    counter += 1
                    connection.write(f"{counter} {command}\n".encode("ascii"))
                    pending[counter] = now
        except (serial.SerialException, OSError, RuntimeError) as exc:
            self.events.put(f"FAULT {exc}")
        finally:
            self.ready = False
            if connection and connection.is_open:
                try:
                    # Arduino also has a 2-second watchdog if this write fails.
                    connection.write(b"0 OFF\n")
                except (serial.SerialException, OSError):
                    pass
                connection.close()
            self.events.put("DISCONNECTED")


class Camera:
    def __init__(self, index):
        self.frame = None
        self.error = "Opening USB camera..."
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(index,), daemon=True)
        self.thread.start()

    def _run(self, index):
        capture = None
        try:
            capture = cv2.VideoCapture(index)
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open USB camera {index}; try another index.")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("USB camera disconnected or frame read failed.")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                image = (rgb.tobytes(), (width, height))
                with self.lock:
                    self.frame, self.error = image, ""
        except Exception as exc:
            with self.lock:
                self.frame, self.error = None, str(exc)
        finally:
            if capture is not None:
                capture.release()

    def stop(self):
        self.stop_event.set()


class DepthWorker:
    """Latest-frame inference; never blocks the motor/UI event loop."""
    def __init__(self):
        self.lock = threading.Lock()
        self.input = None
        self.output = None
        self.generation = 0
        self.error = "Loading Depth Anything V2..."
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.input = frame

    def clear(self):
        with self.lock:
            self.generation += 1
            self.input = self.output = None

    def run(self):
        try:
            from pathlib import Path
            import numpy as np
            import torch
            from PIL import Image
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            model_path = Path(__file__).resolve().parent / "models" / "depth-anything-v2-small"
            processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
            model = AutoModelForDepthEstimation.from_pretrained(model_path, local_files_only=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
            with self.lock:
                self.error = f"Depth ready ({device.upper()}); waiting for camera"
            last = None
            while not self.stop_event.wait(0.01):
                with self.lock:
                    frame = self.input
                    generation = self.generation
                if frame is None or frame is last:
                    continue
                last = frame
                pixels, (width, height) = frame
                rgb = Image.frombytes("RGB", (width, height), pixels)
                inputs = processor(images=rgb, return_tensors="pt")
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.inference_mode():
                    prediction = model(**inputs).predicted_depth
                    prediction = torch.nn.functional.interpolate(prediction.unsqueeze(1), size=(height, width), mode="bicubic", align_corners=False)[0, 0]
                depth = prediction.detach().cpu().numpy()
                depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                depth = cv2.cvtColor(cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
                with self.lock:
                    if generation == self.generation:
                        self.output = (depth.tobytes(), (width, height))
                        self.error = f"Relative depth | {device.upper()}"
        except ModuleNotFoundError as exc:
            with self.lock:
                self.error = f"Missing {exc.name}. Check the project .venv installation."
        except Exception as exc:
            with self.lock:
                self.error = f"Depth unavailable: {exc}"

    def stop(self):
        self.stop_event.set()


class Dashboard:
    BG = (8, 9, 12)
    PANEL = (22, 23, 29)
    TEXT = (246, 246, 250)
    MUTED = (176, 178, 190)
    BLUE = (89, 159, 255)
    RED = (255, 85, 103)
    BORDER = (58, 60, 72)

    DRIVE_PAD = ((pygame.K_w, "W", "Forward"), (pygame.K_a, "A", "Left"),
                 (pygame.K_s, "S", "Reverse"), (pygame.K_d, "D", "Right"))
    CAMERA_PAD = ((pygame.K_UP, "↑", "Tilt down"), (pygame.K_LEFT, "←", "Pan left"),
                  (pygame.K_DOWN, "↓", "Tilt up"), (pygame.K_RIGHT, "→", "Pan right"))
    INDICATOR_KEYS = frozenset(key for key, _, _ in DRIVE_PAD + CAMERA_PAD)

    @staticmethod
    def window_size():
        """Use the desktop work area, leaving room for window borders and taskbar."""
        if os.name == "nt" and os.environ.get("SDL_VIDEODRIVER") != "dummy":
            import ctypes
            from ctypes import wintypes
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
                os.environ.setdefault("SDL_VIDEO_WINDOW_POS", f"{rect.left + 4},{rect.top + 4}")
                return max(320, rect.right - rect.left - 16), max(240, rect.bottom - rect.top - 48)
        width, height = pygame.display.get_desktop_sizes()[0]
        return max(320, width - 20), max(240, height - 70)

    def __init__(self):
        if os.name == "nt":
            # SDL applies this when initializing video. Use physical pixels for
            # both the Pygame surface and its mouse coordinates on scaled desktops.
            os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
        pygame.display.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode(self.window_size())
        pygame.display.set_caption("SUSTAINIQ | Camera and depth")
        self.font = pygame.font.SysFont("segoeui", 19)
        self.small = pygame.font.SysFont("segoeui", 15)
        self.clock = pygame.time.Clock()
        self.link = SerialLink()
        self.depth = DepthWorker()
        self.detector = InspectionDetector()
        self.detection_surface = None
        self.camera = None
        self.old_cameras = []
        self.last_frame = None
        self.video_surface = None
        self.depth_frame = None
        self.depth_surface = None
        self.pi_camera = PiStream()
        self.pi_frame = self.pi_surface = None
        self.pi_status = "Connecting to Pi..."
        self.running = True
        self.dragging = None
        self.arm_target = None
        self.arm_pose = None
        self.last_arm_sent = 0.0
        self.held_pan_key = None
        self.held_tilt_key = None
        self.drive_keys = set()
        self.pressed_keys = set()
        self.key_flash_until = {}
        self.last_drive_sent = 0.0
        self.drive_power = 40  # percent; initial speed for first testing
        self.speed = 15
        self.tilt_speed = 20
        self.camera_index = 1  # USB camera on this workstation
        self.ports = []
        self.port_index = 0
        self.last_ping = 0.0
        self.connection_status = "Disconnected"
        self.notice = "Connect the Arduino, then hold an arrow key to rotate."
        self.telemetry = "Motor: OFF"
        self.tab = "Navigation"
        self.previous_gray = None
        self.events_surface = self.flow_surface = None
        self.arm_grid = None
        self.layout_previews((960, 540))
        self.buttons = {}
        self.refresh_ports()

    @property
    def active(self):
        return self.link.ready

    def refresh_ports(self):
        old = self.ports[self.port_index] if self.ports else None
        self.ports = [p.device for p in list_ports.comports()]
        self.port_index = self.ports.index(old) if old in self.ports else 0

    def connect(self):
        if not self.ports:
            self.notice = "No serial port found. Connect the Uno and refresh."
            return
        try:
            self.link.connect(self.ports[self.port_index])
            self.connection_status = "Connecting..."
        except RuntimeError as exc:
            self.notice = str(exc)

    def disconnect(self):
        self.stop_motion()
        self.link.disconnect()

    def stop_motion(self):
        self.stop_arm()
        self.stop_pan()
        self.stop_tilt()
        self.stop_drive()

    def discard_queued(self, prefix):
        with self.link.commands.mutex:
            kept = [item for item in self.link.commands.queue if not item.startswith(prefix)]
            self.link.commands.queue.clear()
            self.link.commands.queue.extend(kept)

    def stop_pan(self):
        self.held_pan_key = None
        self.discard_queued("JOG ")
        self.link.send("STOP")

    def stop_tilt(self):
        self.held_tilt_key = None
        self.discard_queued("TILT ")
        self.link.send("TILT 0")

    def send_drive(self):
        if not self.link.ready:
            return
        forward = int(pygame.K_s in self.drive_keys) - int(pygame.K_w in self.drive_keys)
        turn = int(pygame.K_d in self.drive_keys) - int(pygame.K_a in self.drive_keys)
        left = max(-1, min(1, forward + turn)) * self.drive_power
        right = max(-1, min(1, forward - turn)) * self.drive_power
        self.discard_queued("DRIVE ")
        self.link.send(f"DRIVE {left} {right}")
        self.last_drive_sent = time.monotonic()

    def stop_drive(self):
        self.drive_keys.clear()
        self.discard_queued("DRIVE ")
        self.link.send("DRIVE 0 0")

    def emergency_off(self):
        self.reset_arm()
        self.held_pan_key = None
        self.held_tilt_key = None
        self.drive_keys.clear()
        while True:
            try:
                self.link.commands.get_nowait()
            except queue.Empty:
                break
        self.link.send("OFF")
        self.notice = "Motor disabled. Press an arrow key to move again."

    def set_speed(self, x):
        self.speed = round(1 + max(0, min(1, (x-self.slider.left)/(self.slider.width - 1)))*44)

    def arm_pixel(self, x, y):
        return (round(self.arm_origin[0] + x * self.arm_scale),
                round(self.arm_origin[1] - y * self.arm_scale))

    def arm_coordinates(self, pos):
        return ((pos[0] - self.arm_origin[0]) / self.arm_scale,
                (self.arm_origin[1] - pos[1]) / self.arm_scale)

    def make_arm_grid(self):
        grid = pygame.Surface(self.arm_pad.size)
        grid.fill((12, 14, 20))
        # Cache the reachable region using the same solver as the mouse control.
        for y in range(0, grid.get_height(), 3):
            for x in range(0, grid.get_width(), 3):
                point = (self.arm_pad.left + x, self.arm_pad.top + y)
                if arm_ik.solve(*self.arm_coordinates(point)):
                    grid.fill((28, 65, 132), (x, y, 3, 3))
        return grid

    def aim_arm(self, pos):
        target = self.arm_coordinates(pos)
        pose = arm_ik.solve(*target)
        if pose is None:
            self.stop_arm()
            self.notice = "Outside arm travel. Hold and drag inside the shaded area."
            return
        self.arm_target = target
        self.arm_pose = pose

    def stop_arm(self):
        if self.dragging == "arm":
            self.dragging = None
            self.discard_queued("ARM ")
            self.link.send("ARMHOLD")

    def reset_arm(self):
        self.stop_arm()
        self.arm_target = None
        self.arm_pose = None

    def set_tilt_speed(self, x):
        self.tilt_speed = round(1 + max(0, min(1, (x-self.tilt_slider.left)/(self.tilt_slider.width - 1)))*59)

    def start_camera(self):
        self.stop_camera()
        self.old_cameras = [c for c in self.old_cameras if c.thread.is_alive()]
        if self.old_cameras:
            self.notice = "Camera is still releasing; try again."
            return
        self.camera = Camera(self.camera_index)

    def stop_camera(self):
        self.detector.clear()
        self.detection_surface = None
        if self.camera:
            self.camera.stop()
            self.old_cameras.append(self.camera)
            self.camera = None
        self.last_frame = self.video_surface = self.depth_frame = self.depth_surface = None
        self.previous_gray = self.events_surface = self.flow_surface = None
        self.depth.clear()

    def tick(self):
        now = time.monotonic()
        if self.link.ready and now - self.last_ping >= 0.5:
            self.link.send("PING")
            self.last_ping = now
        if self.link.ready and self.drive_keys and now - self.last_drive_sent >= 0.25:
            self.send_drive()
        while True:
            try:
                event = self.link.events.get_nowait()
            except queue.Empty:
                break
            if event.startswith("STATE "):
                parts = event.split()
                if len(parts) == 2:
                    self.telemetry = f"Motor: {parts[1]}"
            elif event == "DISCONNECTED":
                self.reset_arm()
                self.held_pan_key = None
                self.held_tilt_key = None
                self.drive_keys.clear()
                self.connection_status = "Disconnected"
            elif event.startswith(("ERR", "FAULT", "WARN", "INFO")):
                self.notice = event
                if "ARM_HOLD" in event or "PCA9685" in event:
                    self.stop_arm()
                if "DRIVE_TIMEOUT_RELEASE_KEYS" in event:
                    self.stop_drive()
                if event.startswith("FAULT"):
                    self.reset_arm()
                    self.held_pan_key = None
                    self.held_tilt_key = None
                    self.drive_keys.clear()
        if self.link.ready:
            self.connection_status = "Connected"
            if self.dragging == "arm" and now - self.last_arm_sent >= 0.1:
                shoulder, elbow, wrist = self.arm_pose
                self.discard_queued("ARM ")
                self.link.send(f"ARM {round(shoulder)} {round(elbow)} {round(wrist)}")
                self.last_arm_sent = now
        if self.camera:
            with self.camera.lock:
                frame = self.camera.frame
            if frame is not None and frame is not self.last_frame:
                if frame[1] != self.preview_input_size:
                    self.layout_previews(frame[1])
                    self.depth_surface = None
                self.video_surface = self.surface_for(frame, frame[1])
                self.last_frame = frame
                if self.tab == "Analysis":
                    self.update_motion_views(frame)
                if self.tab != "Inspection":
                    self.depth.submit(frame)
            if self.tab == "Inspection":
                if frame is None:
                    self.detector.clear()
                    self.detection_surface = self.video_surface = None
                else:
                    annotated = self.detector.tick(frame)
                    if annotated is not None and annotated[1] == frame[1]:
                        self.detection_surface = self.surface_for(annotated, annotated[1])
            with self.depth.lock:
                depth_frame = self.depth.output
            if (depth_frame is not None and depth_frame is not self.depth_frame
                    and depth_frame[1] == self.preview_input_size):
                self.depth_surface = self.surface_for(depth_frame, depth_frame[1])
                self.depth_frame = depth_frame
        with self.pi_camera.lock:
            pi_frame, self.pi_status = self.pi_camera.frame, self.pi_camera.status
        if pi_frame is not self.pi_frame:
            self.pi_frame = pi_frame
            self.pi_surface = None
            if pi_frame is not None:
                self.pi_surface = self.surface_for(pi_frame, pi_frame[1])

    def layout_previews(self, size):
        w, h = self.screen.get_size()
        self.preview_input_size = size
        top = 85 if self.tab == "Navigation" else 53
        area = pygame.Rect(4, top, w-8, h-top-(118 if self.tab == "Navigation" else 5))
        side = min(area.width // 2, max(480, round(area.height * 2 / 3)))
        if self.tab == "Navigation":
            side = area.width // 2
        self.camera_rect = pygame.Rect(area.x, area.y, area.width-side-4, area.height)
        self.depth_rect = pygame.Rect(self.camera_rect.right+4, top, side, area.height)
        right = self.depth_rect.copy()
        self.motion_rect = right.copy()
        self.motion_rect.height = (right.height-22)//2
        self.pi_rect = self.motion_rect.move(0, self.motion_rect.height+22)
        self.arm_pad = pygame.Rect(0, 0, 480, 360)
        if self.arm_pad.width > side or self.arm_pad.height > self.motion_rect.height:
            self.arm_pad = self.arm_pad.fit(self.motion_rect)
        self.arm_pad.center = self.motion_rect.center
        self.arm_card = self.arm_pad.copy()
        radius = arm_ik.MAX_REACH_CM
        self.arm_scale = min((self.arm_pad.width-1)/(2*radius),
                             (self.arm_pad.height-1)/(radius+arm_ik.FOREARM_CM))
        self.arm_origin = (self.arm_pad.centerx, self.arm_pad.centery +
                           (radius-arm_ik.FOREARM_CM)*self.arm_scale/2)
        self.arm_grid = self.make_arm_grid()
        y = h-113
        self.drive_card = pygame.Rect(4,y,210,80)
        self.camera_card = self.drive_card.move(214,0)
        self.speed_card = pygame.Rect(432,y,240,80)
        self.slider = pygame.Rect(545,y+8,115,22)
        self.tilt_slider = self.slider.move(0,35)
        self.footer_y = h-29

    def switch_tab(self, name):
        if self.tab == name:
            return
        self.stop_motion()
        self.dragging = None
        self.pressed_keys.clear()
        self.key_flash_until.clear()
        self.tab = name
        self.detector.clear()
        self.detection_surface = None
        self.previous_gray = self.events_surface = self.flow_surface = None
        self.layout_previews(self.preview_input_size)
        self.buttons.clear()

    def update_motion_views(self, frame):
        pixels, (width, height) = frame
        rgb = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
        small = cv2.resize(rgb, (256, max(1, round(256*height/width))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        prev = self.previous_gray
        self.previous_gray = gray
        if prev is None or prev.shape != gray.shape:
            self.flow_surface = pygame.image.frombuffer(pixels, (width, height), "RGB")
            self.events_surface = None
            return
        delta = gray.astype(np.int16) - prev
        events = np.zeros_like(small)
        events[delta > 12] = (255, 78, 87)
        events[delta < -12] = (70, 153, 255)
        self.events_surface = pygame.image.frombuffer(events.tobytes(), gray.shape[::-1], "RGB")
        overlay = rgb.copy()
        corners = cv2.goodFeaturesToTrack(prev, maxCorners=64, qualityLevel=.02, minDistance=14)
        if corners is not None:
            current, tracked, error = cv2.calcOpticalFlowPyrLK(prev, gray, corners, None)
            valid = (tracked.ravel() == 1) & (error.ravel() < 25)
            if valid.any():
                old, new = corners[valid], current[valid]
                back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, prev, new, None)
                consistent = (returned.ravel() == 1) & (np.linalg.norm(back-old, axis=2).ravel() < 1)
                scale = np.array([width / gray.shape[1], height / gray.shape[0]])
                for start, end in zip(old[consistent, 0], new[consistent, 0]):
                    displacement = end - start
                    distance = np.linalg.norm(displacement)
                    if distance < .8 or not (0 <= end[0] < gray.shape[1] and 0 <= end[1] < gray.shape[0]):
                        continue
                    # Anchor the head at the current feature. Extend tiny arrows for visibility.
                    head = tuple(np.rint(end * scale).astype(int))
                    tail = tuple(np.rint((end - displacement * max(1, 5 / distance)) * scale).astype(int))
                    cv2.arrowedLine(overlay, tail, head, (12, 16, 20), 4, cv2.LINE_AA, tipLength=.35)
                    cv2.arrowedLine(overlay, tail, head, (255, 224, 70), 2, cv2.LINE_AA, tipLength=.35)
        self.flow_surface = pygame.image.frombuffer(overlay.tobytes(), (width, height), "RGB")

    @staticmethod
    def surface_for(frame, bounds):
        pixels, size = frame
        surf = pygame.image.frombuffer(pixels, size, "RGB")
        return surf if size == bounds else pygame.transform.smoothscale(surf, bounds)

    def text(self, value, x, y, color=None, font=None):
        self.screen.blit((font or self.font).render(value, True, color or self.TEXT), (x, y))

    def button(self, name, label, rect, action, enabled=True, danger=False):
        rect = pygame.Rect(rect)
        primary = name in ("connect", "camstart")
        color = (168, 33, 55) if danger else (33, 83, 176) if primary else self.PANEL
        if not enabled:
            color = (22, 23, 28)
        pygame.draw.rect(self.screen, color, rect, border_radius=7)
        edge = self.RED if danger else self.BLUE if primary and enabled else self.BORDER
        pygame.draw.rect(self.screen, edge, rect, 1, border_radius=7)
        rendered = self.small.render(label, True, self.TEXT if enabled else (118, 119, 134))
        self.screen.blit(rendered, rendered.get_rect(center=rect.center))
        self.buttons[name] = (rect, action, enabled)

    def draw_keypad(self, rect, title, keys, accent, now):
        pygame.draw.rect(self.screen, self.PANEL, rect, border_radius=9)
        self.text(title, rect.x + 8, rect.y + 2, accent, self.small)
        gap = 3
        cap_width = min(62, (rect.width - 12 - 2 * gap) // 3)
        origin = rect.centerx - (3 * cap_width + 2 * gap) // 2
        for (key, label, action), (col, row) in zip(keys, ((1, 0), (0, 1), (1, 1), (2, 1))):
            cap = pygame.Rect(origin + col * (cap_width + gap), rect.y + 21 + row * 29, cap_width, 27)
            flash = now < self.key_flash_until.get(key, 0)
            held = key in self.pressed_keys
            fill = accent if flash else tuple(v // 3 for v in accent) if held else self.BG
            pygame.draw.rect(self.screen, fill, cap, border_radius=6)
            pygame.draw.rect(self.screen, accent if held or flash else self.BORDER,
                             cap, 2 if held else 1, border_radius=6)
            ink = self.BG if flash else self.TEXT
            key_text = self.small.render(f"{label} {action}", True, ink)
            if key_text.get_width() > cap.width - 4:
                factor = (cap.width - 4) / key_text.get_width()
                key_text = pygame.transform.smoothscale(key_text, (cap.width - 4, max(1, round(key_text.get_height() * factor))))
            self.screen.blit(key_text, key_text.get_rect(center=cap.center))

    def draw_speed(self, label, slider, value, maximum):
        self.text(f"{label}  {value}°/s", self.speed_card.left + 8, slider.centery - 10, self.TEXT, self.small)
        start = (slider.left, slider.centery)
        knob = (round(slider.left + (value - 1) * (slider.width - 1) / (maximum - 1)), slider.centery)
        pygame.draw.line(self.screen, self.BORDER, start, (slider.right - 1, slider.centery), 4)
        pygame.draw.line(self.screen, self.BLUE, start, knob, 4)
        pygame.draw.circle(self.screen, self.BLUE, knob, 7)

    def draw_arm(self):
        card = self.arm_card
        self.text("Arm  ·  Hold and drag in blue", self.motion_rect.x, self.motion_rect.top - 21, self.RED, self.small)
        pygame.draw.rect(self.screen, self.PANEL, card, border_radius=8)
        pygame.draw.rect(self.screen, self.BORDER, card, 1, border_radius=8)
        self.screen.blit(self.arm_grid, self.arm_pad)
        for x in range(-20, 30, 10):
            px = self.arm_pixel(x, 0)[0]
            pygame.draw.line(self.screen, (61, 79, 111), (px, self.arm_pad.top), (px, self.arm_pad.bottom - 1))
        for y in range(0, 30, 10):
            py = self.arm_pixel(0, y)[1]
            pygame.draw.line(self.screen, (61, 79, 111), (self.arm_pad.left, py), (self.arm_pad.right - 1, py))
        pygame.draw.circle(self.screen, self.TEXT, self.arm_pixel(0, 0), 4)
        label = "Drag to position the wrist" if self.active else "Connect the Uno to move"
        if self.arm_pose:
            x, y = self.arm_target
            shoulder = math.radians(self.arm_pose.shoulder)
            joints = (self.arm_pixel(0, 0), self.arm_pixel(arm_ik.UPPER_CM * math.cos(shoulder),
                                                      arm_ik.UPPER_CM * math.sin(shoulder)),
                      self.arm_pixel(x, y))
            pygame.draw.lines(self.screen, self.RED, False, joints, 5)
            for joint in joints:
                pygame.draw.circle(self.screen, self.TEXT, joint, 4)
            label = f"Target   X {x:.1f}   Y {y:.1f} cm"
            if self.arm_pose.wrist_at_limit:
                label = f"X {x:.1f}   Y {y:.1f} cm   ·   Wrist limit"
        self.text(label, card.x + 10, self.arm_pad.bottom - 21, self.MUTED, self.small)

    def feed(self, title, rect, surface, status):
        self.text(title, rect.x, rect.y-21, self.BLUE, self.small)
        self.screen.fill(self.PANEL, rect)
        if surface is None:
            self.screen.set_clip(rect)
            self.text(status, rect.x+8, rect.centery, self.MUTED, self.small)
            self.screen.set_clip(None)
        else:
            fit = surface.get_rect().fit(rect)
            self.screen.blit(pygame.transform.scale(surface, fit.size), fit)

    def draw(self):
        self.buttons = {}
        self.screen.fill(self.BG)
        width, height = self.screen.get_size()
        for i, name in enumerate(("Navigation", "Analysis", "Inspection")):
            self.button(name, name, (4+i*103, 3, 100, 25), lambda n=name: self.switch_tab(n))
            if self.tab == name:
                pygame.draw.line(self.screen, self.BLUE, (4+i*103,27),(103+i*103,27),2)
        with self.depth.lock:
            depth_status = self.depth.error
        camera_status = self.camera.error if self.camera else "Start USB on Navigation"
        if self.tab == "Analysis":
            self.feed("Relative depth", self.camera_rect, self.depth_surface, depth_status)
            self.feed("Event vision · simulated brightness changes", self.motion_rect, self.events_surface, camera_status or "Waiting for frames")
            self.feed("Optical flow · motion arrows", self.pi_rect, self.flow_surface, camera_status or "Waiting for frames")
            pygame.display.flip()
            return
        if self.tab == "Inspection":
            label = "USB camera · best.pt"
            if self.detector.error:
                label += f" unavailable · {self.detector.error}"
            elif self.video_surface and self.detection_surface is None:
                label += " · loading"
            self.feed(label, self.camera_rect, self.detection_surface or self.video_surface, camera_status)
            self.draw_arm()
            self.feed("Pi camera", self.pi_rect, self.pi_surface, self.pi_status)
            pygame.display.flip()
            return
        port = self.ports[self.port_index] if self.ports else "No port"
        self.button("port", f"{port}  >", (16, 33, 89, 25), self.next_port, not self.link.ready)
        self.button("refresh", "Refresh", (109, 33, 64, 25), self.refresh_ports)
        self.button("connect", "Connect", (177, 33, 68, 25), self.connect, not self.link.ready)
        self.button("disconnect", "Disconnect", (249, 33, 80, 25), self.disconnect)
        self.button("camdown", "−", (345, 33, 25, 25), lambda: self.change_camera(-1))
        self.text(f"USB {self.camera_index}", 376, 36, self.TEXT, self.small)
        self.button("camup", "+", (428, 33, 25, 25), lambda: self.change_camera(1))
        self.button("camstart", "Start USB", (460, 33, 72, 25), self.start_camera)
        self.button("camstop", "Stop USB", (536, 33, 72, 25), self.stop_camera)
        self.text(self.connection_status, 624, 36, self.BLUE if self.link.ready else self.MUTED, self.small)
        self.feed(f"USB camera   ·   {self.telemetry}", self.camera_rect, self.video_surface, camera_status)
        self.feed(depth_status if self.depth_surface else "Relative depth", self.depth_rect, self.depth_surface, depth_status)
        now = time.monotonic()
        self.draw_keypad(self.drive_card, "Drive", self.DRIVE_PAD, self.RED, now)
        self.draw_keypad(self.camera_card, "Camera", self.CAMERA_PAD, self.BLUE, now)
        pygame.draw.rect(self.screen, self.PANEL, self.speed_card, border_radius=7)
        self.draw_speed("Pan", self.slider, self.speed, 45)
        self.draw_speed("Tilt", self.tilt_slider, self.tilt_speed, 60)
        x, y = self.drive_card.x, self.footer_y
        self.button("stop", "Stop [Space]", (x, y, 92, 24), self.stop_motion)
        self.button("off", "Motor off [Esc]", (x + 96, y, 106, 24), self.emergency_off, danger=True)
        status_right = width
        self.screen.set_clip(pygame.Rect(x + 212, y, max(1, status_right - x - 222), 24))
        self.text(self.notice, x + 212, y + 2, self.MUTED, self.small)
        self.screen.set_clip(None)
        pygame.display.flip()

    def next_port(self):
        if self.ports:
            self.port_index = (self.port_index + 1) % len(self.ports)

    def change_camera(self, delta):
        self.camera_index = max(0, self.camera_index + delta)

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key in self.INDICATOR_KEYS and event.key not in self.pressed_keys:
                self.pressed_keys.add(event.key)
                self.key_flash_until[event.key] = time.monotonic() + 0.16
            if event.key == pygame.K_ESCAPE:
                self.emergency_off()
            elif event.key == pygame.K_SPACE:
                self.stop_motion()
            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT) and self.active and event.key != self.held_pan_key:
                self.held_pan_key = event.key
                self.link.send(f"SPEED {self.speed}")
                self.link.send("JOG -1" if event.key == pygame.K_LEFT else "JOG 1")
            elif event.key in (pygame.K_UP, pygame.K_DOWN) and self.active and event.key != self.held_tilt_key:
                self.held_tilt_key = event.key
                self.link.send(f"TSPEED {self.tilt_speed}")
                self.link.send("TILT -1" if event.key == pygame.K_UP else "TILT 1")
            elif event.key in (pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d) and self.active and event.key not in self.drive_keys:
                self.drive_keys.add(event.key)
                self.send_drive()
        elif event.type == pygame.KEYUP:
            self.pressed_keys.discard(event.key)
            if event.key == self.held_pan_key:
                self.stop_pan()
            if event.key == self.held_tilt_key:
                self.stop_tilt()
            if event.key in self.drive_keys:
                self.drive_keys.remove(event.key)
                self.send_drive()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.tab == "Inspection" and self.arm_pad.collidepoint(event.pos) and self.active:
                self.dragging = "arm"
                self.last_arm_sent = 0.0
                self.aim_arm(event.pos)
            elif self.tab == "Navigation" and self.slider.collidepoint(event.pos):
                self.dragging = "pan"
                self.set_speed(event.pos[0])
            elif self.tab == "Navigation" and self.tilt_slider.collidepoint(event.pos):
                self.dragging = "tilt"
                self.set_tilt_speed(event.pos[0])
            else:
                for rect, action, enabled in self.buttons.values():
                    if enabled and rect.collidepoint(event.pos):
                        action()
                        break
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            if self.dragging == "arm":
                if self.arm_pad.collidepoint(event.pos):
                    self.aim_arm(event.pos)
                else:
                    self.stop_arm()
            elif self.dragging == "pan":
                self.set_speed(event.pos[0])
            else:
                self.set_tilt_speed(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.stop_arm()
            if self.dragging == "pan" and self.link.ready:
                self.link.send(f"SPEED {self.speed}")
            elif self.dragging == "tilt" and self.link.ready:
                self.link.send(f"TSPEED {self.tilt_speed}")
            self.dragging = None
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.stop_arm()
            self.pressed_keys.clear()
            self.key_flash_until.clear()
            self.dragging = None
            if self.held_pan_key is not None or self.held_tilt_key is not None or self.drive_keys:
                self.stop_motion()

    def run(self):
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.tick()
                self.draw()
                self.clock.tick(30)
        finally:
            self.close()

    def close(self):
        self.pi_camera.stop()
        self.link.disconnect()
        self.stop_camera()
        self.depth.stop()
        self.detector.stop()
        if self.link.thread:
            self.link.thread.join(timeout=0.5)
        pygame.quit()


if __name__ == "__main__":
    Dashboard().run()
