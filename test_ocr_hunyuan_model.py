import os
import cv2
import re
import time
import torch 
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from PIL import Image
from ultralytics import YOLO
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

# ==============================================================================
# SECTION 1: CONFIGURATION & CONSTANTS
# ==============================================================================

class Config:
    # Model Paths
    YOLO_MODEL_PATH = 'prescription_best_100_epo.pt' # Ensure this exists
    HUNYUAN_MODEL_PATH = "tencent/HunyuanOCR"
    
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

    @staticmethod
    def setup_directories():
        os.makedirs(Config.SAVE_DIR, exist_ok=True)
        os.makedirs(Config.REPROCESSED_DIR, exist_ok=True)
        os.makedirs(Config.OCR_RESULTS_DIR, exist_ok=True)

# ==============================================================================
# SECTION 2: IMAGE UTILITIES (Math & Geometry)
# ==============================================================================

class ImageUtils:
    @staticmethod
    def order_points(pts):
        """Orders coordinates: top-left, top-right, bottom-right, bottom-left."""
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
        """
        Takes an image and mask points, flattens the document to a 2D plane.
        """
        try:
            # 1. Approximate the contour to a 4-point polygon
            contour = np.array(mask_points, dtype=np.int32)
            peri = cv2.arcLength(contour, True)
            approx = None
            
            # Dynamic approximation to find a rectangle
            for eps in [0.02, 0.05, 0.1]:
                temp_approx = cv2.approxPolyDP(contour, eps * peri, True)
                if len(temp_approx) == 4:
                    approx = temp_approx
                    break
            
            # Fallback to bounding rect if polygon fails
            if approx is None:
                rect = cv2.minAreaRect(contour)
                approx = np.int32(cv2.boxPoints(rect))

            # 2. Apply Perspective Transform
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

# ==============================================================================
# SECTION 3: HUNYUAN OCR ENGINE (The Brain)
# ==============================================================================

class HunyuanOCREngine:
    def __init__(self):
        print(f"[INFO] Loading Hunyuan Model from {Config.HUNYUAN_MODEL_PATH}...")
        self.device_map = "auto" if torch.cuda.is_available() else "cpu"
        
        self.processor = AutoProcessor.from_pretrained(
            Config.HUNYUAN_MODEL_PATH, 
            use_fast=False
        )
        self.model = HunYuanVLForConditionalGeneration.from_pretrained(
            Config.HUNYUAN_MODEL_PATH,
            attn_implementation="eager",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=self.device_map
        )
        self.device = next(self.model.parameters()).device
        print("[INFO] Hunyuan Model Loaded.")

    def _clean_repeated_substrings(self, text):
        """Cleans generation artifacts."""
        n = len(text)
        if n < 8000: return text
        for length in range(2, n // 10 + 1):
            candidate = text[-length:]
            count = 0
            i = n - length
            while i >= 0 and text[i:i + length] == candidate:
                count += 1
                i -= length
            if count >= 10:
                return text[:n - length * (count - 1)]
        return text

    def predict(self, pil_image):
        """
        Runs inference on a PIL Image object.
        """
        prompt = (
            "Extract all the information from the main body of the document image and "
            "represent it in markdown format, ignoring headers and footers, "
            "Tables should be expressed in HTML format, formulas in the document "
            "should be represented using latex format, and the parsing should be "
            "organized according to the reading order"
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }]

        text_inputs = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_inputs], images=pil_image, padding=True, return_tensors="pt")
        inputs = inputs.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False)

        input_len = inputs.input_ids.shape[1]
        generated_ids_trimmed = generated_ids[:, input_len:]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return self._clean_repeated_substrings(output_text)

# ==============================================================================
# SECTION 4: DATA PARSER (The Logic)
# ==============================================================================

class PrescriptionParser:
    @staticmethod
    def parse(raw_text):
        lines = raw_text.split("\n")
        data = {
            "medication": "N/A", 
            "quantity": "N/A", 
            "intake_time": "N/A", 
            "amount_each_intake": "N/A"
        }

        def find_value(idx):
            for j in range(idx + 1, len(lines)):
                if lines[j].strip(): return lines[j].strip()
            return "N/A"

        for i, line in enumerate(lines):
            if "Medication" in line:
                match = re.search(r'Medication\s*(.*)', line)
                data["medication"] = match.group(1).strip() if match and match.group(1).strip() else find_value(i)
            
            if "Quantity" in line:
                match = re.search(r'Quantity\s*(.*)', line)
                data["quantity"] = match.group(1).strip() if match and match.group(1).strip() else find_value(i)

            if "每天" in line:
                data["intake_time"] = line.strip()
                match = re.search(r'每次(\d+顆)', line)
                if match: data["amount_each_intake"] = match.group(1)
        
        return data

# ==============================================================================
# SECTION 5: DOCUMENT SCANNER SYSTEM (The Controller)
# ==============================================================================

class DocumentScanner:
    def __init__(self):
        Config.setup_directories()
        
        # 1. Load YOLO (Fast Detection)
        print(f"[INFO] Loading YOLO: {Config.YOLO_MODEL_PATH}...")
        self.yolo_model = YOLO(Config.YOLO_MODEL_PATH) if os.path.exists(Config.YOLO_MODEL_PATH) else YOLO('yolov8n-seg.pt') # Fallback
        
        # 2. Load Hunyuan (Slow OCR)
        self.ocr_engine = HunyuanOCREngine()
        
        # 3. State Variables
        self.countdown_start = None
        self.frames_cooldown = 0
        self.target_mask = None

    def process_capture(self, frame, mask_points):
        """Handles the event when a document is successfully captured."""
        print("[INFO] Processing captured document...")
        
        # 1. Warping
        warped_img = ImageUtils.warp_perspective(frame, mask_points)
        if warped_img is None: return

        # 2. Save Debug Image
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        save_path = os.path.join(Config.REPROCESSED_DIR, f"scan_{ts}.jpg")
        cv2.imwrite(save_path, warped_img)
        
        # 3. Convert to PIL for Hunyuan
        pil_image = Image.fromarray(cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB))
        
        # 4. Run AI
        print("[INFO] Running Hunyuan Inference (this may take a moment)...")
        raw_text = self.ocr_engine.predict(pil_image)
        
        # 5. Parse Data
        structured_data = PrescriptionParser.parse(raw_text)
        
        # 6. Output
        print("\n" + "="*40)
        print(f"   OCR RESULTS ({ts})")
        print("="*40)
        for k, v in structured_data.items():
            print(f"{k.replace('_', ' ').title().ljust(20)}: {v}")
        print("="*40 + "\n")

    def run(self):
        # Camera Setup
        cap = cv2.VideoCapture(3, cv2.CAP_DSHOW) # Try 0 first
        if not cap.isOpened():
            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) # Try 1 if 0 fails
        
        if not cap.isOpened():
            print("[ERROR] No Camera Found.")
            return

        # Setup GUI (Matplotlib)
        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 8))
        ret, frame = cap.read()
        h, w = frame.shape[:2]
        
        # Setup Zone
        zh, zw = int(h * Config.ZONE_SCALE_HEIGHT), int(h * Config.ZONE_SCALE_HEIGHT * Config.PORTRAIT_ASPECT_RATIO)
        zx1, zy1 = int((w - zw)/2), int((h - zh)/2)
        zx2, zy2 = zx1 + zw, zy1 + zh

        im_display = ax.imshow(np.zeros((h, w, 3), dtype='uint8'))
        plt.title("Prescription Scanner (YOLO + Hunyuan)")
        ax.axis('off')

        print("[INFO] System Ready. Align document in the box.")

        try:
            while plt.fignum_exists(fig.number):
                ret, frame = cap.read()
                if not ret: break

                # Handle Cooldown
                if self.frames_cooldown > 0:
                    self.frames_cooldown -= 1
                    cv2.putText(frame, "Processing...", (zx1, zy1-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                else:
                    # Run YOLO
                    results = self.yolo_model(frame, verbose=False, conf=Config.CONFIDENCE_THRESHOLD)
                    
                    doc_ready = False
                    
                    # Logic: Check if mask exists and fits in the zone
                    if results[0].masks:
                        for box, mask in zip(results[0].boxes, results[0].masks):
                            bx1,by1,bx2,by2 = box.xyxy[0].int().tolist()
                            cx, cy = (bx1+bx2)//2, (by1+by2)//2
                            
                            # Check center in zone
                            if (zx1 < cx < zx2) and (zy1 < cy < zy2):
                                # Check size (Fit Percentage)
                                if (bx2-bx1) >= zw * Config.FIT_PERCENTAGE:
                                    doc_ready = True
                                    self.target_mask = mask.xy[0]
                                    
                                    # Visualization
                                    pts = np.array(self.target_mask, np.int32).reshape((-1, 1, 2))
                                    cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                                    break
                    
                    # Countdown Logic
                    if doc_ready:
                        if self.countdown_start is None:
                            self.countdown_start = datetime.now()
                        else:
                            elapsed = ( datetime.now() - self.countdown_start).total_seconds()
                            countdown_val = 3 - int(elapsed)
                            
                            # Draw Countdown
                            cv2.putText(frame, str(countdown_val), (zx1+50, zy1+100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0,0,255), 5)
                            
                            if elapsed >= 3:
                                # TRIGGER CAPTURE
                                cv2.putText(frame, "CAPTURING...", (zx1, zy1+100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)
                                
                                # Process immediately
                                self.process_capture(frame, self.target_mask)
                                
                                # Reset
                                self.frames_cooldown = Config.CAPTURE_COOLDOWN_FRAMES
                                self.countdown_start = None
                                self.target_mask = None
                    else:
                        self.countdown_start = None

                    # Draw Zone Box
                    color = (0, 255, 0) if not self.countdown_start else (0, 0, 255)
                    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), color, 2)

                # Update Display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                im_display.set_data(rgb_frame)
                plt.pause(0.001)

        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            cap.release()
            plt.close()
            print("[INFO] Scanner Closed.")

# ==============================================================================
# SECTION 6: ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    scanner = DocumentScanner()
    scanner.run()