#!/usr/bin/env python3
"""
Raspberry Pi 3B client for the burn assessment project.

Steps shown on the TFT:
  1. Tap to start
  2. Camera live view + countdown (aim at the burn) -> photo is taken
  3. Measure HEALTHY skin with the MLX90614
  4. Measure the BURN with the MLX90614
  5. Send photo + temperatures to the laptop AI
  6. Show the result, then the instructions (what to do / what NOT to do)

Run it with Thonny (green Run button). Press ESC on a keyboard to quit.
"""
import os
import time

import numpy as np
import pygame
import requests
from picamera2 import Picamera2
from smbus2 import SMBus

# ======================= SETTINGS (edit these) =======================
LAPTOP_URL = "156.176.140.244"   # <- your laptop's IP + :5000/analyze
SCREEN_SIZE = (480, 320)                          # 3.5" TFT
ADJUST_SECONDS = 10          # time to aim the camera
SENSOR_PREP_SECONDS = 6      # time to place the sensor
SENSOR_READ_SECONDS = 3      # time we average the readings
REQUEST_TIMEOUT = 60         # seconds to wait for the AI

# Optional: a picture of the nearest hospital (leave "" until you have it)
HOSPITAL_IMAGE_PATH = ""

I2C_BUS = 1
MLX_ADDR = 0x5A
MLX_REG_OBJECT = 0x07

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO_PATH = os.path.join(HERE, "capture.jpg")

# ======================= COLORS =======================
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (60, 220, 100)
YELLOW = (250, 210, 60)
RED = (240, 70, 70)
BLUE = (70, 150, 250)
DEGREE_COLORS = {"1st degree": GREEN, "2nd degree": YELLOW, "3rd degree": RED}


# ======================= MLX90614 =======================
def mlx_read(bus):
    """Return the object temperature in C."""
    raw = bus.read_word_data(MLX_ADDR, MLX_REG_OBJECT)
    if raw & 0x8000:
        raise IOError("MLX90614 error flag")
    return raw * 0.02 - 273.15


# ======================= SCREEN =======================
class Screen:
    def __init__(self):
        pygame.init()
        pygame.mouse.set_visible(False)
        self.surface = pygame.display.set_mode(SCREEN_SIZE, pygame.FULLSCREEN)
        self.title_font = pygame.font.SysFont(None, 38)
        self.text_font = pygame.font.SysFont(None, 28)
        self.small_font = pygame.font.SysFont(None, 23)
        self.big_font = pygame.font.SysFont(None, 90)

    def _wrap(self, text, font, max_width):
        lines, line = [], ""
        for word in text.split():
            test = (line + " " + word).strip()
            if font.size(test)[0] <= max_width:
                line = test
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        return lines

    def text(self, text, y, font=None, color=WHITE, center=True):
        font = font or self.text_font
        for line in self._wrap(text, font, SCREEN_SIZE[0] - 30):
            img = font.render(line, True, color)
            x = (SCREEN_SIZE[0] - img.get_width()) // 2 if center else 15
            self.surface.blit(img, (x, y))
            y += img.get_height() + 3
        return y

    def message(self, title, lines, title_color=BLUE, footer=None, font=None):
        self.surface.fill(BLACK)
        y = self.text(title, 10, self.title_font, title_color) + 6
        for line in lines:
            y = self.text(line, y, font or self.text_font, WHITE, center=False) + 4
        if footer:
            self.text(footer, SCREEN_SIZE[1] - 26, self.small_font, YELLOW)
        pygame.display.flip()

    def camera_frame(self, frame_bgr, banner, seconds_left):
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])   # picamera2 gives BGR order
        h, w = rgb.shape[:2]
        img = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
        self.surface.blit(pygame.transform.scale(img, SCREEN_SIZE), (0, 0))
        pygame.draw.rect(self.surface, BLACK, (0, 0, SCREEN_SIZE[0], 62))
        self.text(banner, 8, self.text_font, YELLOW)
        big = self.big_font.render(str(seconds_left), True, WHITE)
        self.surface.blit(big, ((SCREEN_SIZE[0] - big.get_width()) // 2,
                                SCREEN_SIZE[1] - big.get_height() - 8))
        pygame.display.flip()


def check_quit():
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            raise SystemExit


def wait_for_tap():
    """Wait for a touch on the TFT (it works like a mouse click) or any key."""
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                raise SystemExit
            if e.type in (pygame.MOUSEBUTTONDOWN, pygame.FINGERDOWN, pygame.KEYDOWN):
                return
        time.sleep(0.05)


# ======================= STEPS =======================
def step_camera(screen, cam):
    end = time.time() + ADJUST_SECONDS
    while True:
        check_quit()
        left = int(end - time.time()) + 1
        if left <= 0:
            break
        screen.camera_frame(cam.capture_array(), "Aim the camera at the burn. Photo in:", left)
    cam.capture_file(PHOTO_PATH)

    screen.surface.fill(BLACK)
    img = pygame.image.load(PHOTO_PATH)
    screen.surface.blit(pygame.transform.scale(img, SCREEN_SIZE), (0, 0))
    pygame.draw.rect(screen.surface, BLACK, (0, 0, SCREEN_SIZE[0], 40))
    screen.text("Photo taken!", 6, screen.title_font, GREEN)
    pygame.display.flip()
    time.sleep(2)


def step_sensor(screen, bus, title, lines):
    """Show instructions + live temperature, then average a few readings."""
    end_prep = time.time() + SENSOR_PREP_SECONDS
    while time.time() < end_prep:
        check_quit()
        left = int(end_prep - time.time()) + 1
        try:
            live = f"{mlx_read(bus):.1f} C"
        except OSError:
            live = "-- C"
        screen.message(title, lines + [f"Live reading: {live}"],
                       footer=f"Measuring starts in {left}s")
        time.sleep(0.2)

    values = []
    end_read = time.time() + SENSOR_READ_SECONDS
    while time.time() < end_read:
        check_quit()
        try:
            values.append(mlx_read(bus))
        except OSError:
            pass
        screen.message("Measuring...", ["Keep the sensor steady!"], YELLOW)
        time.sleep(0.2)

    if not values:
        raise RuntimeError("No readings from the MLX90614. Check the wiring.")
    avg = sum(values) / len(values)
    screen.message("Saved", [f"{title}: {avg:.1f} C"], GREEN)
    time.sleep(1.5)
    return avg


def step_send(screen, t_burn, t_healthy):
    screen.message("Analyzing...", ["Sending data to the AI.", "Please wait."], YELLOW)
    with open(PHOTO_PATH, "rb") as f:
        r = requests.post(
            LAPTOP_URL,
            files={"image": ("capture.jpg", f, "image/jpeg")},
            data={"temp_burn": f"{t_burn:.2f}", "temp_healthy": f"{t_healthy:.2f}"},
            timeout=REQUEST_TIMEOUT,
        )
    r.raise_for_status()
    return r.json()


# ======================= RESULT PAGES =======================
def page_result(screen, result):
    s = screen.surface
    s.fill(BLACK)
    photo = pygame.image.load(PHOTO_PATH)
    w, h = photo.get_size()
    photo = pygame.transform.smoothscale(photo, (int(w * 200 / h), 200))
    s.blit(photo, ((SCREEN_SIZE[0] - photo.get_width()) // 2, 0))

    color = DEGREE_COLORS.get(result["degree"], WHITE)
    y = screen.text(f"{result['degree']} burn ({result['confidence'] * 100:.0f}%)",
                    205, screen.title_font, color)
    y = screen.text(f"Temperature difference: {result['dT']:+.1f} C", y, screen.small_font)
    if result.get("temp_warning"):
        screen.text(result["temp_warning"], y, screen.small_font, YELLOW)
    screen.text("Tap for instructions", 298, screen.small_font, GREEN)
    pygame.display.flip()


def page_emergency(screen, result):
    hospital = result.get("hospital", {})
    s = screen.surface
    s.fill(BLACK)
    y = screen.text("EMERGENCY", 8, screen.title_font, RED)
    if HOSPITAL_IMAGE_PATH and os.path.exists(HOSPITAL_IMAGE_PATH):
        img = pygame.image.load(HOSPITAL_IMAGE_PATH)
        w, h = img.get_size()
        img = pygame.transform.smoothscale(img, (int(w * 170 / h), 170))
        s.blit(img, ((SCREEN_SIZE[0] - img.get_width()) // 2, y + 4))
        y += 178
    y = screen.text("This looks like a severe burn.", y + 4, screen.text_font)
    y = screen.text(hospital.get("text", "Go to the nearest hospital now."), y, screen.text_font)
    if hospital.get("phone"):
        screen.text("Call: " + hospital["phone"], y + 4, screen.title_font, GREEN)
    screen.text("Tap to continue", 298, screen.small_font, YELLOW)
    pygame.display.flip()


def page_actions(screen, result):
    lines = [f"{i}. {a}" for i, a in enumerate(result["actions"], 1)]
    screen.message("What to do", lines, GREEN, footer="Tap for what NOT to do", font=screen.small_font)


def page_donts(screen, result):
    lines = ["- " + d for d in result["do_not"]]
    screen.message("What NOT to do", lines, RED, footer="Tap to start again", font=screen.small_font)


# ======================= MAIN =======================
def main():
    screen = Screen()
    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    time.sleep(1)   # let the camera adjust its exposure

    try:
        with SMBus(I2C_BUS) as bus:
            while True:
                screen.message(
                    "Burn Assessment",
                    ["1. Aim the camera at the burn (photo is automatic).",
                     "2. Measure healthy skin with the infrared sensor.",
                     "3. Measure the burn with the infrared sensor.",
                     "4. Read the result and instructions."],
                    footer="Tap the screen to start", font=screen.small_font)
                wait_for_tap()
                try:
                    step_camera(screen, cam)
                    t_healthy = step_sensor(
                        screen, bus, "Healthy skin",
                        ["Hold the sensor 2-3 cm from HEALTHY skin", "next to the burn. Keep it steady."])
                    t_burn = step_sensor(
                        screen, bus, "Burn",
                        ["Now hold the sensor 2-3 cm from the BURN.", "Keep it steady."])
                    result = step_send(screen, t_burn, t_healthy)

                    pages = [page_result]
                    if result.get("emergency"):
                        pages.append(page_emergency)
                    pages += [page_actions, page_donts]
                    for page in pages:
                        page(screen, result)
                        wait_for_tap()
                except requests.RequestException as err:
                    screen.message("Connection error",
                                   ["Could not reach the laptop AI.",
                                    "Check the Wi-Fi, the IP address, and that laptop_server.py is running.",
                                    str(err)[:70]],
                                   RED, footer="Tap to try again", font=screen.small_font)
                    wait_for_tap()
                except Exception as err:
                    screen.message("Error", [str(err)[:150]], RED, footer="Tap to try again")
                    wait_for_tap()
    finally:
        cam.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
