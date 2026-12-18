"""
Flask backend for the DrowsiGuard drowsiness detection system — Phase 2.

Pipeline:
  1. Decode image bytes → BGR frame
  2. MediaPipe face detection → face bbox, eye bboxes, EAR
  3. Crop face region → face model inference
  4. Crop eye regions → eye model inference (averaged L/R)
  5. Fuse predictions with temporal engine (PERCLOS, state machine, etc.)
  6. Return full JSON response with bounding boxes

Debug mode: saves every 50th frame's crops to backend/debug/

Endpoints: /health, /predict, /reset
"""

import os
import time
from threading import Lock
# pyrefly: ignore [missing-import]
from flask import Flask, request, jsonify
from flask_cors import CORS

from utils.preprocessing import decode_image, crop_region, prepare_tensor
from utils.inference import InferenceEngine
from utils.fusion import FusionEngine
from utils.face_detection import FaceDetector
from utils.arduino_bridge import ArduinoBridge
import atexit

import cv2

# Global threading lock to ensure thread safety for non-thread-safe ML components (MediaPipe & ONNX)
pipeline_lock = Lock()

# ── Configuration ────────────────────────────────────────────────
FACE_MODEL = os.environ.get(
    "FACE_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "drowsiness_resnet50.onnx"),
)
EYE_MODEL = os.environ.get(
    "EYE_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "eye_resnet50.onnx"),
)

# Debug mode: save crops every N frames
DEBUG_ENABLED = False
DEBUG_SAVE_EVERY_N = 50
DEBUG_DIR = os.path.join(os.path.dirname(__file__), "debug")

# ── App setup ────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow cross-origin from Vite dev server

# ── Create debug directory ───────────────────────────────────────
os.makedirs(DEBUG_DIR, exist_ok=True)  # app.py writes latest_frame.jpg here every frame
if DEBUG_ENABLED:
    print(f"[app] Debug mode ON — saving crops every {DEBUG_SAVE_EVERY_N} frames to {DEBUG_DIR}")

# ── Load models at startup ───────────────────────────────────────
print("=" * 60)
print("  DrowsiGuard Backend — Phase 2 Starting up")
print("=" * 60)

inference_engine = InferenceEngine(FACE_MODEL, EYE_MODEL)
fusion_engine = FusionEngine()
face_detector = FaceDetector()
arduino = ArduinoBridge()
atexit.register(arduino.close)

# Global frame counter for debug saving
_frame_counter = 0

print("[app] Models loaded. Server ready.")
print("=" * 60)


def _debug_save(frame, face_crop, left_crop, right_crop, frame_num,
                detection, face_result, eye_result):
    """Save debug crops and print diagnostic info."""
    if not DEBUG_ENABLED or frame_num % DEBUG_SAVE_EVERY_N != 0:
        return

    print(f"\n{'='*60}")
    print(f"[DEBUG] Frame #{frame_num}")
    print(f"{'='*60}")

    # Save full frame
    cv2.imwrite(os.path.join(DEBUG_DIR, "frame.jpg"), frame)
    print(f"  frame shape: {frame.shape}")

    # Face detection info
    print(f"  face_detected: {detection['face_detected']}")
    if detection["face_bbox"]:
        bb = detection["face_bbox"]
        print(f"  face_bbox: x={bb['x']}, y={bb['y']}, w={bb['w']}, h={bb['h']}")

    # Save face crop
    if face_crop is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, "face_crop.jpg"), face_crop)
        print(f"  face_crop shape: {face_crop.shape}")
    else:
        print(f"  face_crop: NONE")

    # Eye detection info
    has_left = detection.get("left_eye_bbox") is not None
    has_right = detection.get("right_eye_bbox") is not None
    print(f"  left_eye_detected: {has_left}")
    print(f"  right_eye_detected: {has_right}")

    if has_left and detection["left_eye_bbox"]:
        bb = detection["left_eye_bbox"]
        print(f"  left_eye_bbox: x={bb['x']}, y={bb['y']}, w={bb['w']}, h={bb['h']}")
    if has_right and detection["right_eye_bbox"]:
        bb = detection["right_eye_bbox"]
        print(f"  right_eye_bbox: x={bb['x']}, y={bb['y']}, w={bb['w']}, h={bb['h']}")

    # Save eye crops
    if left_crop is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, "left_eye.jpg"), left_crop)
        print(f"  left_eye_crop shape: {left_crop.shape}")
    else:
        print(f"  left_eye_crop: NONE")

    if right_crop is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, "right_eye.jpg"), right_crop)
        print(f"  right_eye_crop shape: {right_crop.shape}")
    else:
        print(f"  right_eye_crop: NONE")

    # EAR
    if detection.get("eye_aspect_ratio") is not None:
        print(f"  EAR: {detection['eye_aspect_ratio']}")

    # Raw model probabilities
    if face_result:
        print(f"  FACE model → {face_result[0]} ({face_result[1]:.4f})")
    if eye_result:
        print(f"  EYE  model → class={eye_result[0]}, conf={eye_result[1]:.4f}, "
              f"time={eye_result[2]:.1f}ms")

    print(f"{'='*60}\n")


# ── Routes ───────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check — confirms models are loaded and server is alive."""
    return jsonify({
        "status": "ok",
        "models_loaded": True,
        "face_model": os.path.basename(FACE_MODEL),
        "eye_model": os.path.basename(EYE_MODEL),
        "thresholds": fusion_engine.get_thresholds(),
        "features": [
            "mediapipe_face_detection",
            "facemesh_eye_extraction",
            "perclos",
            "state_machine_hysteresis",
            "score_smoothing",
            "alert_severity_levels",
        ],
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept an image, run the full Phase 2 pipeline, and return JSON.
    """
    global _frame_counter

    # Validate upload
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        pipeline_start = time.perf_counter()
        _frame_counter += 1

        # ── 1. Decode image ─────────────────────────────────────
        file_bytes = file.read()
        frame = decode_image(file_bytes)
        
        # Save the latest received frame for diagnostics
        cv2.imwrite(os.path.join(DEBUG_DIR, "latest_frame.jpg"), frame)

        with pipeline_lock:
            # ── 2. Face detection (MediaPipe) ───────────────────────
            t_det = time.perf_counter()
            detection = face_detector.detect(frame)
            detection_ms = (time.perf_counter() - t_det) * 1000

            if not detection["face_detected"]:
                # ── NO FACE: do NOT increase drowsiness score ───────
                no_face_result = {
                    "face_prediction": "No Face",
                    "face_confidence": 0.0,
                    "eye_prediction": "No Eye",
                    "eye_confidence": 0.0,
                    "face_inference_ms": 0.0,
                    "eye_inference_ms": 0.0,
                    "inference_time_ms": 0.0,
                }
                fused = fusion_engine.update(no_face_result, detection)
                fused["detection_ms"] = round(detection_ms, 1)
                fused["total_pipeline_ms"] = round(
                    (time.perf_counter() - pipeline_start) * 1000, 1
                )
                fused["status"] = "NO FACE DETECTED"
                fused["beep"] = False
                fused["eye_prediction_model"] = "No Eye"
                fused["eye_prediction_ear"] = "No Eye"

                # Debug save for no-face frames too
                _debug_save(frame, None, None, None, _frame_counter,
                           detection, None, None)

                arduino.send(fused)
                return jsonify(fused)

            # ── 3. Crop face → face model ───────────────────────────
            face_crop = crop_region(frame, detection["face_bbox"])
            face_tensor = prepare_tensor(face_crop)
            
            # Save face crop on every request
            cv2.imwrite(os.path.join(DEBUG_DIR, "face_crop.jpg"), face_crop)

            # Face model inference
            t_face = time.perf_counter()
            face_class, face_conf = inference_engine.predict_face(face_tensor)
            face_ms = (time.perf_counter() - t_face) * 1000

            # ── 4. Crop eyes → eye model (averaged L/R) ────────────
            has_eyes = (
                detection["left_eye_bbox"] is not None
                and detection["right_eye_bbox"] is not None
            )

            left_crop = None
            right_crop = None
            eye_class = None
            eye_conf = None
            eye_ms = 0.0
            eye_result_tuple = None
            eye_prediction_ear = "Eye_Not_Found"

            if has_eyes:
                left_crop = crop_region(frame, detection["left_eye_bbox"])
                right_crop = crop_region(frame, detection["right_eye_bbox"])
                
                # Save raw eye crops on every request
                cv2.imwrite(os.path.join(DEBUG_DIR, "left_eye_crop.jpg"), left_crop)
                cv2.imwrite(os.path.join(DEBUG_DIR, "right_eye_crop.jpg"), right_crop)
                
                # Print eye crop diagnostics and dimensions as requested
                l_h, l_w = left_crop.shape[:2]
                r_h, r_w = right_crop.shape[:2]
                l_coord = detection["left_eye_bbox"]
                r_coord = detection["right_eye_bbox"]
                
                print(f"\n[EYE MODEL EXECUTION]")
                print(f"  1. Left Eye Crop Size: {l_w}x{l_h}, Right Eye Crop Size: {r_w}x{r_h}")
                print(f"  2. Left Eye Coordinates: x={l_coord['x']}, y={l_coord['y']}, w={l_coord['w']}, h={l_coord['h']}")
                print(f"  3. Right Eye Coordinates: x={r_coord['x']}, y={r_coord['y']}, w={r_coord['w']}, h={r_coord['h']}")
                print(f"  4. left_eye_width: {l_coord['w']}")
                print(f"     left_eye_height: {l_coord['h']}")
                print(f"     right_eye_width: {r_coord['w']}")
                print(f"     right_eye_height: {r_coord['h']}")
                
                left_tensor = prepare_tensor(left_crop)
                right_tensor = prepare_tensor(right_crop)

                # Resized crops sent to the ONNX model
                left_resized = cv2.resize(left_crop, (224, 224))
                right_resized = cv2.resize(right_crop, (224, 224))
                
                # Save the actual eye crop images being sent to the ONNX model only when debugging
                if DEBUG_ENABLED and _frame_counter % DEBUG_SAVE_EVERY_N == 0:
                    cv2.imwrite("left_eye_crop_sent.png", left_resized)
                    cv2.imwrite("right_eye_crop_sent.png", right_resized)
                    cv2.imwrite("eye_debug.png", left_resized)
                    try:
                        cv2.imwrite(os.path.join(os.path.dirname(__file__), "..", "eye_debug.png"), left_resized)
                        print("  5. Saved eye_debug.png to project root directory.")
                    except Exception as e:
                        print(f"  5. Failed to save eye_debug.png to project root: {e}")

                # Eye model inference (averaged L/R)
                eye_class, eye_conf, eye_ms = inference_engine.predict_eyes_averaged(
                    left_tensor, right_tensor
                )
                eye_result_tuple = (eye_class, eye_conf, eye_ms)

                # ── 7. EAR / MODEL DISAGREEMENT warning ──────────────
                ear = detection.get("eye_aspect_ratio")
                if ear is not None and ear < 0.20 and eye_class == "Open_Eyes":
                    print("[WARNING] EAR / MODEL DISAGREEMENT")
                
                # ── 8. Temporary diagnostic mode: EAR-only state detection ──
                eye_prediction_ear = "Closed_Eyes" if (ear is not None and ear < 0.20) else "Open_Eyes"

                inference_result = {
                    "face_prediction": face_class,
                    "face_confidence": round(face_conf, 4),
                    "eye_prediction": eye_prediction_ear,  # Override with EAR classification
                    "eye_confidence": 1.0,                 # Full confidence for geometry rule
                    "face_inference_ms": round(face_ms, 1),
                    "eye_inference_ms": round(eye_ms, 1),
                    "inference_time_ms": round(face_ms + eye_ms, 1),
                }
            else:
                # ── EYE NOT FOUND: do NOT default to Open Eyes ──────
                eye_class = "Eye_Not_Found"
                eye_prediction_ear = "Eye_Not_Found"
                inference_result = {
                    "face_prediction": face_class,
                    "face_confidence": round(face_conf, 4),
                    "eye_prediction": "Eye_Not_Found",
                    "eye_confidence": 0.0,
                    "face_inference_ms": round(face_ms, 1),
                    "eye_inference_ms": 0.0,
                    "inference_time_ms": round(face_ms, 1),
                }

            # Debug save
            _debug_save(frame, face_crop, left_crop, right_crop, _frame_counter,
                       detection, (face_class, face_conf), eye_result_tuple)

            # ── 5. Temporal fusion ──────────────────────────────────
            fused = fusion_engine.update(inference_result, detection)

            # Inject both predictions for comparative display
            fused["eye_prediction_model"] = eye_class
            fused["eye_prediction_ear"] = eye_prediction_ear

            # ── 6. Add pipeline timing ──────────────────────────────
            total_pipeline_ms = (time.perf_counter() - pipeline_start) * 1000
            fused["detection_ms"] = round(detection_ms, 1)
            fused["total_pipeline_ms"] = round(total_pipeline_ms, 1)

            arduino.send(fused)
            return jsonify(fused)

    except ValueError as e:
        # Image decode failed
        return jsonify({
            "face_prediction": "No Face",
            "eye_prediction": "No Eye",
            "drowsiness_score": 0,
            "status": "NO FACE DETECTED",
            "beep": False,
            "error": str(e),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Inference error: {str(e)}"}), 500


@app.route("/reset", methods=["POST"])
def reset():
    """Reset the fusion engine's temporal state and session counters."""
    global _frame_counter
    with pipeline_lock:
        fusion_engine.reset()
        _frame_counter = 0
    return jsonify({"status": "reset", "message": "Session state cleared."})


# ── Entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
