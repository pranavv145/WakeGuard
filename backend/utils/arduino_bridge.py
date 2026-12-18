"""
Sends the DrowsiGuard state to an Arduino over USB serial.

Codes sent (one character, only when the level changes, plus a 1 s keep-alive):
  '0' = awake / no face   -> all off
  '1' = face model says "Drowsy" for FACE_DROWSY_HOLD_S -> yellow LED + quieter tone
        (stays on until the face model says "Non Drowsy")
  '2' = DROWSINESS ALERT, or eyes closed for CLOSED_EYES_ALERT_S -> red LED + loudest constant tone

Port: set ARDUINO_PORT (e.g. COM3 or /dev/cu.usbmodem1101), or leave unset to auto-detect.
If no Arduino is found the backend keeps running normally.
"""

import os
import time
import threading

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # pyserial not installed
    serial = None

BAUD = 115200
CLOSED_EYES_ALERT_S = 1.0   # eyes shut this long -> red alarm immediately
FACE_DROWSY_HOLD_S = 1.0    # face must read "Drowsy" this long before yellow turns on
KEEPALIVE_S = 1.0


def _find_port():
    port = os.environ.get("ARDUINO_PORT")
    if port:
        return port
    if serial is None:
        return None
    for p in serial.tools.list_ports.comports():
        text = f"{p.description} {p.manufacturer or ''} {p.device}".lower()
        if any(k in text for k in ("arduino", "ch340", "usbmodem", "ttyacm", "wch", "usb serial")):
            return p.device
    return None


class ArduinoBridge:
    def __init__(self):
        self.ser = None
        self.last_code = None
        self.last_sent_at = 0.0
        self.face_drowsy_since = None   # when the current run of "Drowsy" frames started
        self.yellow_on = False
        self.lock = threading.Lock()
        self._connect()

    def _connect(self):
        if serial is None:
            print("[arduino] pyserial not installed - run: pip install pyserial")
            return
        port = _find_port()
        if not port:
            print("[arduino] No Arduino found. Set ARDUINO_PORT to its port. Continuing without it.")
            return
        try:
            self.ser = serial.Serial(port, BAUD, timeout=0)
            time.sleep(2)  # Uno R3 resets when the port opens
            print(f"[arduino] Connected on {port}")
        except Exception as e:
            print(f"[arduino] Could not open {port}: {e}")
            self.ser = None

    def _update_face_drowsy(self, result: dict, now: float):
        face = result.get("face_prediction", "")
        if face == "Drowsy":
            if self.face_drowsy_since is None:
                self.face_drowsy_since = now
            if now - self.face_drowsy_since >= FACE_DROWSY_HOLD_S:
                self.yellow_on = True
        elif face == "Non Drowsy":
            self.face_drowsy_since = None
            self.yellow_on = False
        # "No Face": keep the current yellow state (e.g. head drooping out of frame)

    def code_for(self, result: dict, now: float = None) -> str:
        now = time.time() if now is None else now
        self._update_face_drowsy(result, now)
        status = result.get("status", "")
        closed_s = result.get("eye_closure_duration_s") or 0.0
        if status == "DROWSINESS ALERT" or closed_s >= CLOSED_EYES_ALERT_S:
            return "2"
        if self.yellow_on:
            return "1"
        return "0"

    def send(self, result: dict):
        if self.ser is None:
            return
        now = time.time()
        with self.lock:
            code = self.code_for(result, now)
            if code == self.last_code and now - self.last_sent_at < KEEPALIVE_S:
                return
            try:
                self.ser.write(code.encode())
                self.last_code = code
                self.last_sent_at = now
            except Exception as e:
                print(f"[arduino] Write failed ({e}); disconnecting.")
                self.ser = None

    def close(self):
        if self.ser is not None:
            try:
                self.ser.write(b"0")
                self.ser.close()
            except Exception:
                pass
