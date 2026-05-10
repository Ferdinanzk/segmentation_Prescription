import os
import re
import sys
import cv2
import json
import base64
import time
import shutil
import threading
import subprocess
import requests
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO

# ==============================================================================
# SECTION 1: CONFIGURATION
# ==============================================================================

class Config:
    # Model Paths
    YOLO_MODEL_PATH = 'prescription_best_100_epo.pt'

    # Ollama Settings
    OLLAMA_URL = "http://localhost:11434/api/generate"
    OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
    OLLAMA_MODELS = ["minicpm-v", "llama3.2-vision", "llava"]  # Tried in order
    OLLAMA_TIMEOUT = 180
    OLLAMA_MAX_RETRIES = 2

    # Ollama executable (auto-detected if not in PATH)
    OLLAMA_EXE = None  # Set automatically at startup

    # Directory Setup
    SAVE_DIR = 'captured_documents'
    REPROCESSED_DIR = os.path.join(SAVE_DIR, 'scanned_results')
    OCR_RESULTS_DIR = os.path.join(SAVE_DIR, 'ocr_results')

    # Camera & Detection Settings
    ZONE_SCALE_HEIGHT = 0.8
    PORTRAIT_ASPECT_RATIO = 3.0 / 4.0
    CAPTURE_COOLDOWN_FRAMES = 50
    FIT_PERCENTAGE = 0.90
    TARGET_WIDTH = 1000
    TARGET_HEIGHT = int(TARGET_WIDTH / PORTRAIT_ASPECT_RATIO)
    CONFIDENCE_THRESHOLD = 0.80

    # Image Preprocessing
    ENHANCE_CONTRAST = True
    SHARPEN_IMAGE = True
    DENOISE_IMAGE = True

    @staticmethod
    def setup_directories():
        os.makedirs(Config.SAVE_DIR, exist_ok=True)
        os.makedirs(Config.REPROCESSED_DIR, exist_ok=True)
        os.makedirs(Config.OCR_RESULTS_DIR, exist_ok=True)


# ==============================================================================
# SECTION 1B: OLLAMA AUTO-SETUP (Find, Start, Pull)
# ==============================================================================

class OllamaSetup:
    """Automatically find Ollama executable, start the server, and pull models."""

    COMMON_PATHS = [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        os.path.expandvars(r"%PROGRAMFILES%\Ollama\ollama.exe"),
        os.path.expandvars(r"%USERPROFILE%\AppData\Local\Programs\Ollama\ollama.exe"),
    ]

    @staticmethod
    def find_ollama():
        """Find the ollama executable on this system."""
        # 1. Check if already in PATH
        found = shutil.which("ollama")
        if found:
            Config.OLLAMA_EXE = found
            return found

        # 2. Check common Windows install paths
        for path in OllamaSetup.COMMON_PATHS:
            if os.path.isfile(path):
                Config.OLLAMA_EXE = path
                return path

        return None

    @staticmethod
    def is_server_running():
        """Check if the Ollama API server is responding."""
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=3)
            return resp.status_code == 200
        except (requests.ConnectionError, requests.Timeout):
            return False

    @staticmethod
    def start_server():
        """Start 'ollama serve' in the background if not already running."""
        if OllamaSetup.is_server_running():
            print("[INFO] Ollama server is already running.")
            return True

        exe = Config.OLLAMA_EXE or OllamaSetup.find_ollama()
        if not exe:
            print("[ERROR] Ollama executable not found. Install from: https://ollama.com/download/windows")
            return False

        print(f"[INFO] Starting Ollama server: {exe} serve")
        try:
            # Launch 'ollama serve' detached so it stays running after script exits
            subprocess.Popen(
                [exe, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32" else 0,
            )

            # Wait for server to become ready
            for i in range(15):
                time.sleep(1)
                if OllamaSetup.is_server_running():
                    print("[INFO] Ollama server started successfully.")
                    return True
                print(f"[INFO] Waiting for Ollama server... ({i+1}s)")

            print("[ERROR] Ollama server did not start within 15 seconds.")
            return False

        except Exception as e:
            print(f"[ERROR] Failed to start Ollama: {e}")
            return False

    @staticmethod
    def ensure_ready():
        """Full setup: find exe -> start server -> return True if ready."""
        exe = OllamaSetup.find_ollama()
        if not exe:
            print("=" * 55)
            print("  OLLAMA NOT FOUND")
            print("  Download from: https://ollama.com/download/windows")
            print("  Then re-run this script.")
            print("=" * 55)
            return False

        print(f"[INFO] Ollama found: {exe}")
        return OllamaSetup.start_server()


# ==============================================================================
# SECTION 2: IMAGE UTILITIES
# ==============================================================================

class ImageUtils:
    @staticmethod
    def order_points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @staticmethod
    def warp_perspective(image, mask_points):
        try:
            contour = np.array(mask_points, dtype=np.int32)
            peri = cv2.arcLength(contour, True)
            approx = None

            for eps in [0.02, 0.05, 0.1]:
                temp_approx = cv2.approxPolyDP(contour, eps * peri, True)
                if len(temp_approx) == 4:
                    approx = temp_approx
                    break

            if approx is None:
                rect = cv2.minAreaRect(contour)
                approx = np.int32(cv2.boxPoints(rect))

            ordered_pts = ImageUtils.order_points(approx.reshape(4, 2))
            dst = np.array([
                [0, 0],
                [Config.TARGET_WIDTH - 1, 0],
                [Config.TARGET_WIDTH - 1, Config.TARGET_HEIGHT - 1],
                [0, Config.TARGET_HEIGHT - 1]
            ], dtype="float32")

            M = cv2.getPerspectiveTransform(ordered_pts, dst)
            warped = cv2.warpPerspective(image, M, (Config.TARGET_WIDTH, Config.TARGET_HEIGHT))
            return warped
        except Exception as e:
            print(f"[ERROR] Warping failed: {e}")
            return None

    @staticmethod
    def enhance_for_ocr(image):
        """Preprocess image to maximize OCR accuracy."""
        enhanced = image.copy()

        # 1. Denoise while preserving edges
        if Config.DENOISE_IMAGE:
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)

        # 2. Increase contrast using CLAHE on L channel (LAB color space)
        if Config.ENHANCE_CONTRAST:
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        # 3. Sharpen to make text crisper
        if Config.SHARPEN_IMAGE:
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ], dtype=np.float32)
            enhanced = cv2.filter2D(enhanced, -1, kernel)

        return enhanced

    @staticmethod
    def crop_icon_row(image, row_ratio_start=0.78, row_ratio_end=0.92):
        """
        Crop the bottom icon row (checkmark area) from the prescription.
        The intake-time icons are typically in the bottom ~15% of the document.
        """
        h, w = image.shape[:2]
        y_start = int(h * row_ratio_start)
        y_end = int(h * row_ratio_end)
        cropped = image[y_start:y_end, :]

        # Upscale the small icon row for better vision model accuracy
        scale = 2.0
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
        return cropped


# ==============================================================================
# SECTION 3: OLLAMA VISION OCR ENGINE (Improved)
# ==============================================================================

class OllamaOCREngine:
    """Two-pass Ollama vision engine: text extraction + icon row analysis."""

    # --- PASS 1: Main text extraction ---
    PROMPT_TEXT = """You are reading a Taiwanese hospital prescription (處方箋).
This is from a hospital like 慈濟醫院, 長庚醫院, etc.

Extract these fields from the prescription image. Read BOTH Chinese (繁體中文) and English text.

Return ONLY a JSON object:
{
  "medication_name": "Full name from the 藥名/Medication row. Include code number, brand name, generic name, and strength. Example: '024 Allegra (Fexofenadine) 60mg/tab'",
  "quantity": "From 總量/Quantity field. Include number and unit. Example: '14 顆 (1片4顆)'",
  "administration_text": "Copy the EXACT text from the 用法用量/Administration and Dosage section. This line usually starts with【口服】or【外用】. Example: '【口服】每天兩次, 早晚飯後使用, 每次1顆, 共7天'",
  "amount_each_intake": "How many pills per dose, from the administration text. Example: '每次1顆'",
  "warning": "From 注意事項及警語/Instructions & Warning section (usually highlighted in a red box or red border). Copy the EXACT Chinese text character by character. Return 'N/A' if not visible."
}

Rules:
- Copy text exactly as printed, do not translate or paraphrase
- For medication_name, include everything on that row (code + English + Chinese names)
- Return ONLY valid JSON"""

    # --- PASS 2: Icon row analysis ---
    PROMPT_ICONS = """This image shows an icon row from a Taiwanese hospital prescription bag.
There are exactly 6 icons in a row, from LEFT to RIGHT:

1. 早上 Morning — has a rooster drawing. Below it says "早上 Morning"
2. 中午 Noon — has a sun drawing. Below it says "中午 Noon"
3. 晚上 Night — has a moon/crescent drawing. Below it says "晚上 Night"
4. 睡前 Bedtime — has a bed with "zzZ" drawing. Below it says "睡前 Bedtime"
5. 飯前 Before meals — has a plate/utensil drawing. Below it says "飯前 Before meals"
6. 飯後 After meals — has a plate/utensil drawing. Below it says "飯後 After meals"

IMPORTANT: Some icons have a large letter "V" printed ON TOP of the icon. This "V" is the checkmark.
If an icon does NOT have a "V" on it, it means false.
Only mark true if you can clearly see a "V" letter ON the icon.
Be strict — if unsure, mark false.

Return ONLY a JSON object:
{
  "morning": true or false,
  "noon": true or false,
  "night": true or false,
  "bedtime": true or false,
  "before_meals": true or false,
  "after_meals": true or false
}"""

    def __init__(self):
        print("[INFO] Ollama OCR Engine (two-pass) initializing...")

        # Auto-find and start Ollama server if needed
        if not OllamaSetup.ensure_ready():
            self.active_model = None
            return

        self.active_model = self._find_or_pull_model()
        if self.active_model:
            print(f"[INFO] Using model: {self.active_model}")
        else:
            print("[ERROR] No vision model available in Ollama!")

    def _check_ollama_running(self):
        """Check if Ollama server is reachable."""
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            return resp.status_code == 200, resp
        except requests.ConnectionError:
            return False, None

    def _get_installed_models(self):
        """Return list of installed model names."""
        ok, resp = self._check_ollama_running()
        if not ok:
            return None  # Ollama not running
        return [m["name"] for m in resp.json().get("models", [])]

    def _pull_model(self, model_name):
        """
        Pull (download) a model via Ollama API.
        Streams progress to console so the user sees download status.
        """
        print(f"\n{'='*55}")
        print(f"  DOWNLOADING MODEL: {model_name}")
        print(f"  This is a one-time download. Please wait...")
        print(f"{'='*55}\n")

        try:
            resp = requests.post(
                "http://localhost:11434/api/pull",
                json={"name": model_name, "stream": True},
                stream=True,
                timeout=1800  # 30 min timeout for large downloads
            )
            resp.raise_for_status()

            last_status = ""
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    status = data.get("status", "")

                    # Show progress for download steps
                    if "total" in data and "completed" in data:
                        total = data["total"]
                        completed = data["completed"]
                        if total > 0:
                            pct = completed / total * 100
                            size_gb = total / (1024**3)
                            done_gb = completed / (1024**3)
                            bar_len = 30
                            filled = int(bar_len * completed / total)
                            bar = "█" * filled + "░" * (bar_len - filled)
                            print(f"\r  [{bar}] {pct:5.1f}% ({done_gb:.2f}/{size_gb:.2f} GB) {status}",
                                  end="", flush=True)
                    elif status != last_status:
                        print(f"  {status}")
                        last_status = status

                except json.JSONDecodeError:
                    continue

            print(f"\n\n[INFO] Model '{model_name}' downloaded successfully!")
            return True

        except requests.ConnectionError:
            print(f"[ERROR] Lost connection to Ollama during download.")
            return False
        except requests.Timeout:
            print(f"[ERROR] Download timed out. Try manually: ollama pull {model_name}")
            return False
        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            return False

    def _find_or_pull_model(self):
        """Find an installed vision model, or auto-download one."""
        # Step 1: Check if Ollama is running at all
        installed = self._get_installed_models()
        if installed is None:
            print("[ERROR] Cannot connect to Ollama.")
            print("[INFO]  To fix this:")
            print("        1. Install Ollama: https://ollama.com/download/windows")
            print("        2. Start it:       ollama serve")
            print("        Then re-run this script.")
            return None

        print(f"[INFO] Installed Ollama models: {installed}")

        # Step 2: Check if a preferred vision model is already installed
        for preferred in Config.OLLAMA_MODELS:
            for installed_name in installed:
                if preferred in installed_name:
                    return installed_name

        # Step 3: Check for any vision-capable model already installed
        vision_keywords = ["vision", "llava", "minicpm", "bakllava"]
        for installed_name in installed:
            if any(kw in installed_name.lower() for kw in vision_keywords):
                print(f"[INFO] Found alternative vision model: {installed_name}")
                return installed_name

        # Step 4: No vision model found — auto-pull the best one
        print(f"\n[INFO] No vision model found locally.")
        target_model = Config.OLLAMA_MODELS[0]  # minicpm-v (best for Chinese)
        print(f"[INFO] Will auto-download '{target_model}' (~5GB)...")

        if self._pull_model(target_model):
            # Verify it's now available
            updated = self._get_installed_models()
            if updated:
                for name in updated:
                    if target_model in name:
                        return name
            # Fallback: return the name we pulled
            return target_model

        # Step 5: Auto-pull failed — give manual instructions
        print(f"\n[ERROR] Auto-download failed. Please pull manually:")
        for m in Config.OLLAMA_MODELS:
            print(f"        ollama pull {m}")
        return None

    def _encode_image(self, cv2_image, quality=95):
        """Encode CV2 image to base64 string."""
        _, buffer = cv2.imencode('.jpg', cv2_image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return base64.b64encode(buffer).decode('utf-8')

    def _call_ollama(self, prompt, image_b64, retry=0):
        """Send a request to Ollama with retry logic."""
        payload = {
            "model": self.active_model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": 1500,
            }
        }

        try:
            resp = requests.post(Config.OLLAMA_URL, json=payload,
                                 timeout=Config.OLLAMA_TIMEOUT)
            resp.raise_for_status()
            return resp.json().get("response", "")
        except (requests.ConnectionError, requests.Timeout) as e:
            if retry < Config.OLLAMA_MAX_RETRIES:
                print(f"[WARN] Ollama request failed, retrying ({retry + 1}/{Config.OLLAMA_MAX_RETRIES})...")
                time.sleep(2)
                return self._call_ollama(prompt, image_b64, retry + 1)
            print(f"[ERROR] Ollama request failed after retries: {e}")
            return None
        except Exception as e:
            print(f"[ERROR] Ollama error: {e}")
            return None

    def _safe_parse_json(self, raw_text):
        """Robustly extract JSON from model response."""
        if not raw_text:
            return {}

        text = raw_text.strip()

        # Strip markdown code fences
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1].strip()

        # Find outermost JSON braces
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try fixing common issues: trailing commas, single quotes
            text = text.replace("'", '"')
            text = text.rstrip(',').rstrip()
            try:
                return json.loads(text)
            except json.JSONDecodeError as e:
                print(f"[WARN] JSON parse failed: {e}")
                print(f"[DEBUG] Attempted to parse: {text[:200]}...")
                return {}

    def predict(self, cv2_image):
        """
        Two-pass OCR:
          Pass 1: Extract text fields from the full enhanced image
          Pass 2: Analyze the cropped icon row for intake timing checkmarks
        Merge both results into final structured output.
        """
        if not self.active_model:
            print("[ERROR] No Ollama vision model available.")
            return None

        # --- Preprocessing ---
        enhanced = ImageUtils.enhance_for_ocr(cv2_image)
        icon_crop = ImageUtils.crop_icon_row(enhanced)

        full_b64 = self._encode_image(enhanced)
        icon_b64 = self._encode_image(icon_crop)

        # --- Pass 1: Text extraction ---
        print("[INFO] Pass 1/2: Extracting text fields...")
        t1 = time.time()
        raw_text = self._call_ollama(self.PROMPT_TEXT, full_b64)
        text_data = self._safe_parse_json(raw_text) if raw_text else {}
        print(f"[INFO] Pass 1 done ({time.time() - t1:.1f}s)")

        # --- Pass 2: Icon row checkmarks ---
        print("[INFO] Pass 2/2: Reading intake time icons...")
        t2 = time.time()
        raw_icons = self._call_ollama(self.PROMPT_ICONS, icon_b64)
        icon_data = self._safe_parse_json(raw_icons) if raw_icons else {}
        print(f"[INFO] Pass 2 done ({time.time() - t2:.1f}s)")

        # --- Merge results ---
        intake_time = self._format_intake_time(icon_data, text_data)

        # --- Calculate total intake ---
        admin_text = text_data.get("administration_text", "")
        amount_str = text_data.get("amount_each_intake", "")
        total_intake = self._calculate_total_intake(admin_text, amount_str)

        result = {
            "medication_name": text_data.get("medication_name", "N/A"),
            "quantity": text_data.get("quantity", "N/A"),
            "intake_time": intake_time,
            "amount_each_intake": text_data.get("amount_each_intake", "N/A"),
            "total_intake": total_intake,
            "warning": text_data.get("warning", "N/A"),
        }

        # Validate: flag any fields that are still N/A
        missing = [k for k, v in result.items() if v == "N/A" and k != "warning"]
        if missing:
            print(f"[WARN] Could not extract: {', '.join(missing)}")

        # Store raw responses for debugging
        result["_debug"] = {
            "raw_text_response": raw_text,
            "raw_icon_response": raw_icons,
            "text_data": text_data,
            "icon_data": icon_data,
            "model_used": self.active_model,
        }

        return result

    def _calculate_total_intake(self, admin_text, amount_str):
        """
        Calculate total medicine intake from administration text.
        Example: '每天兩次, 早晚飯後使用, 每次1顆, 共7天'
          -> frequency=2, per_dose=1, days=7 -> total=2*1*7=14顆
        """
        if not admin_text:
            return "N/A"

        # --- 1. Extract frequency (times per day) ---
        frequency = None
        # Match patterns like 每天兩次, 每日三次, 一天四次
        cn_num_map = {
            "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8,
        }
        freq_match = re.search(r'(?:每天|每日|一天|1天)([一二兩三四五六七八\d]+)次', admin_text)
        if freq_match:
            val = freq_match.group(1)
            frequency = cn_num_map.get(val) or (int(val) if val.isdigit() else None)

        # --- 2. Extract amount per dose ---
        per_dose = None
        # From amount_each_intake field first: '每次1顆'
        combined = f"{amount_str} {admin_text}"
        dose_match = re.search(r'每次(\d+(?:\.\d+)?)\s*(?:顆|粒|錠|片|包|ml|CC)', combined)
        if dose_match:
            per_dose = float(dose_match.group(1))

        # --- 3. Extract duration (days) ---
        days = None
        days_match = re.search(r'共(\d+)天', admin_text)
        if days_match:
            days = int(days_match.group(1))

        # --- 4. Calculate ---
        if frequency and per_dose and days:
            total = frequency * per_dose * days
            # Format nicely: show as int if whole number
            if total == int(total):
                total = int(total)
            return f"{total}顆 ({frequency}次/天 × {int(per_dose) if per_dose == int(per_dose) else per_dose}顆/次 × {days}天)"

        # Partial info fallback
        parts = []
        if frequency:
            parts.append(f"{frequency}次/天")
        if per_dose:
            parts.append(f"{int(per_dose) if per_dose == int(per_dose) else per_dose}顆/次")
        if days:
            parts.append(f"{days}天")
        if parts:
            return f"N/A (partial: {' × '.join(parts)})"

        return "N/A"

    def _parse_intake_from_text(self, admin_text):
        """Extract intake timing from the Chinese administration text as ground truth."""
        if not admin_text:
            return {}

        result = {}
        # Morning/evening patterns
        if "早" in admin_text:
            result["morning"] = True
        if "晚" in admin_text:
            result["night"] = True
        if "中午" in admin_text or "午" in admin_text and "晚" not in admin_text[:admin_text.index("午")] if "午" in admin_text else False:
            result["noon"] = True
        if "睡前" in admin_text:
            result["bedtime"] = True
        if "飯前" in admin_text:
            result["before_meals"] = True
        if "飯後" in admin_text:
            result["after_meals"] = True

        # Frequency patterns
        if "每天兩次" in admin_text or "一天兩次" in admin_text:
            # Twice daily — if morning detected, night is likely too
            if result.get("morning") and "night" not in result:
                result["night"] = True
            if result.get("night") and "morning" not in result:
                result["morning"] = True
        if "每天三次" in admin_text or "一天三次" in admin_text:
            result.update({"morning": True, "noon": True, "night": True})
        if "每天四次" in admin_text or "一天四次" in admin_text:
            result.update({"morning": True, "noon": True, "night": True, "bedtime": True})

        return result

    def _format_intake_time(self, icon_data, text_data):
        """
        Combine icon checkmarks + administration text into readable intake_time.
        Uses text-based parsing as ground truth, icon data as supplement.
        """
        admin_text = text_data.get("administration_text", "")

        # Parse intake timing from the actual Chinese text (most reliable)
        text_parsed = self._parse_intake_from_text(admin_text)

        # Use text-parsed results as primary, icon data only if text parsing found nothing
        timing = text_parsed if text_parsed else icon_data

        parts = []
        time_map = [
            ("morning", "早上 Morning"),
            ("noon", "中午 Noon"),
            ("night", "晚上 Night"),
            ("bedtime", "睡前 Bedtime"),
        ]
        meal_map = [
            ("before_meals", "飯前 Before meals"),
            ("after_meals", "飯後 After meals"),
        ]

        for key, label in time_map:
            if timing.get(key, False):
                parts.append(f"✓ {label}")

        for key, label in meal_map:
            if timing.get(key, False):
                parts.append(f"✓ {label}")

        icon_summary = " | ".join(parts) if parts else ""

        if icon_summary and admin_text:
            return f"{admin_text} [{icon_summary}]"
        elif admin_text:
            return admin_text
        elif icon_summary:
            return icon_summary
        else:
            return "N/A"


# ==============================================================================
# SECTION 4: DOCUMENT SCANNER SYSTEM (Non-blocking OCR)
# ==============================================================================

class DocumentScanner:
    def __init__(self):
        Config.setup_directories()

        # 1. Load YOLO
        print(f"[INFO] Loading YOLO: {Config.YOLO_MODEL_PATH}...")
        if os.path.exists(Config.YOLO_MODEL_PATH):
            self.yolo_model = YOLO(Config.YOLO_MODEL_PATH)
        else:
            print(f"[WARN] YOLO model not found, using default")
            self.yolo_model = YOLO('yolov8n-seg.pt')

        # 2. Load Ollama OCR Engine
        self.ocr_engine = OllamaOCREngine()

        # 3. State
        self.countdown_start = None
        self.frames_cooldown = 0
        self.target_mask = None
        self.is_processing = False
        self.last_result_summary = "Waiting for scan..."

    def _process_in_thread(self, frame, mask_points):
        """Run OCR in background thread so camera feed stays responsive."""
        self.is_processing = True
        self.last_result_summary = "Scanning..."

        try:
            warped_img = ImageUtils.warp_perspective(frame, mask_points)
            if warped_img is None:
                self.last_result_summary = "Warp failed"
                return

            ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

            # Save raw + enhanced images for debugging
            cv2.imwrite(os.path.join(Config.REPROCESSED_DIR, f"raw_{ts}.jpg"), warped_img)
            enhanced = ImageUtils.enhance_for_ocr(warped_img)
            cv2.imwrite(os.path.join(Config.REPROCESSED_DIR, f"enhanced_{ts}.jpg"), enhanced)

            # Run two-pass OCR
            result = self.ocr_engine.predict(warped_img)

            if result is None:
                self.last_result_summary = "OCR failed"
                return

            # Print results
            print("\n" + "=" * 55)
            print(f"   PRESCRIPTION OCR RESULTS ({ts})")
            print("=" * 55)
            for key, value in result.items():
                if key.startswith("_"):
                    continue
                label = key.replace('_', ' ').title()
                print(f"  {label.ljust(22)}: {value}")
            print("=" * 55 + "\n")

            # Save to JSON (without debug data)
            save_data = {k: v for k, v in result.items() if not k.startswith("_")}
            save_data["_timestamp"] = ts
            save_data["_model"] = self.ocr_engine.active_model

            result_path = os.path.join(Config.OCR_RESULTS_DIR, f"ocr_{ts}.json")
            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)

            # Update status overlay
            med = result.get("medication_name", "?")[:40]
            self.last_result_summary = f"OK: {med}"

        except Exception as e:
            print(f"[ERROR] Processing failed: {e}")
            self.last_result_summary = f"Error: {e}"
        finally:
            self.is_processing = False

    def process_capture(self, frame, mask_points):
        """Launch OCR in a background thread."""
        if self.is_processing:
            print("[WARN] Already processing, skipping.")
            return

        t = threading.Thread(target=self._process_in_thread,
                             args=(frame.copy(), mask_points.copy()),
                             daemon=True)
        t.start()

    def run(self):
        # Try multiple camera indices
        cap = None
        for idx in [2, 1, 0,]:
            test_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if test_cap.isOpened():
                cap = test_cap
                print(f"[INFO] Camera opened on index {idx}")
                break
            test_cap.release()

        if cap is None:
            print("[ERROR] No Camera Found.")
            return

        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 8))
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot read from camera.")
            cap.release()
            return

        h, w = frame.shape[:2]

        zh = int(h * Config.ZONE_SCALE_HEIGHT)
        zw = int(zh * Config.PORTRAIT_ASPECT_RATIO)
        zx1, zy1 = int((w - zw) / 2), int((h - zh) / 2)
        zx2, zy2 = zx1 + zw, zy1 + zh

        im_display = ax.imshow(np.zeros((h, w, 3), dtype='uint8'))
        plt.title("Prescription Scanner (YOLO + Ollama Vision)")
        ax.axis('off')

        print("[INFO] System Ready. Align document in the box.")

        try:
            while plt.fignum_exists(fig.number):
                ret, frame = cap.read()
                if not ret:
                    break

                draw = frame.copy()

                if self.frames_cooldown > 0:
                    self.frames_cooldown -= 1
                elif not self.is_processing:
                    results = self.yolo_model(frame, verbose=False,
                                              conf=Config.CONFIDENCE_THRESHOLD)

                    doc_ready = False

                    if results[0].masks:
                        for box, mask in zip(results[0].boxes, results[0].masks):
                            bx1, by1, bx2, by2 = box.xyxy[0].int().tolist()
                            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

                            if (zx1 < cx < zx2) and (zy1 < cy < zy2):
                                if (bx2 - bx1) >= zw * Config.FIT_PERCENTAGE:
                                    doc_ready = True
                                    self.target_mask = mask.xy[0]

                                    pts = np.array(self.target_mask, np.int32).reshape((-1, 1, 2))
                                    cv2.polylines(draw, [pts], True, (0, 255, 0), 2)
                                    break

                    if doc_ready:
                        if self.countdown_start is None:
                            self.countdown_start = datetime.now()
                        else:
                            elapsed = (datetime.now() - self.countdown_start).total_seconds()
                            countdown_val = 3 - int(elapsed)

                            cv2.putText(draw, str(max(countdown_val, 0)),
                                        (zx1 + 50, zy1 + 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 5)

                            if elapsed >= 3:
                                self.process_capture(frame, self.target_mask)
                                self.frames_cooldown = Config.CAPTURE_COOLDOWN_FRAMES
                                self.countdown_start = None
                                self.target_mask = None
                    else:
                        self.countdown_start = None

                # --- Draw UI overlays ---
                # Zone box
                if self.is_processing:
                    color = (0, 255, 255)  # Yellow while processing
                elif self.countdown_start:
                    color = (0, 0, 255)    # Red during countdown
                else:
                    color = (0, 255, 0)    # Green default

                cv2.rectangle(draw, (zx1, zy1), (zx2, zy2), color, 2)

                # Status bar at top
                status = "PROCESSING..." if self.is_processing else self.last_result_summary
                cv2.putText(draw, status, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Update display
                rgb_frame = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
                im_display.set_data(rgb_frame)
                plt.pause(0.001)

        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            cap.release()
            plt.close()
            print("[INFO] Scanner Closed.")


# ==============================================================================
# SECTION 5: QUICK TEST MODE
# ==============================================================================

def test_single_image(image_path):
    """Test OCR on a single image file (no camera needed)."""
    Config.setup_directories()
    engine = OllamaOCREngine()

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return None

    print(f"[INFO] Testing OCR on: {image_path}")
    print(f"[INFO] Image size: {img.shape[1]}x{img.shape[0]}")

    result = engine.predict(img)

    if result:
        print("\n" + "=" * 55)
        print("   PRESCRIPTION OCR RESULTS")
        print("=" * 55)
        for key, value in result.items():
            if key.startswith("_"):
                continue
            label = key.replace('_', ' ').title()
            print(f"  {label.ljust(22)}: {value}")
        print("=" * 55)

        # Also save result
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        save_data = {k: v for k, v in result.items() if not k.startswith("_")}
        result_path = os.path.join(Config.OCR_RESULTS_DIR, f"test_{ts}.json")
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] Saved to: {result_path}")

    return result


# ==============================================================================
# SECTION 6: ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Test mode: python test_ocr_ollama.py "Screenshot 2026-03-18 223924.jpg"
        test_single_image(sys.argv[1])
    else:
        # Live camera mode
        scanner = DocumentScanner()
        scanner.run()
