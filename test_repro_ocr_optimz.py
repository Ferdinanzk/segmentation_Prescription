import cv2
import os
import time
import threading
import numpy as np
import easyocr
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO

# --- Configuration ---
MODEL_PATH = 'prescription_best_100_epo.pt' 
SAVE_DIR = 'captured_documents'
REPROCESSED_DIR = os.path.join(SAVE_DIR, 'scanned_results')
OCR_RESULTS_DIR = os.path.join(SAVE_DIR, 'ocr_results')

# Settings
ZONE_SCALE_HEIGHT = 0.85
PORTRAIT_ASPECT_RATIO = 3.0 / 4.0
CAPTURE_COOLDOWN_FRAMES = 60
FIT_PERCENTAGE = 0.85
TARGET_WIDTH = 1000
TARGET_HEIGHT = int(TARGET_WIDTH / PORTRAIT_ASPECT_RATIO)

# Global State
is_processing = False
last_ocr_result = "Waiting for scan..."

# --- Initialize OCR ---
print("Initializing EasyOCR...")
reader = easyocr.Reader(['en', 'ch_tra'], gpu=True) 

# --- Helper Functions (Same as before) ---
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]; rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]; rect[3] = pts[np.argmax(diff)]
    return rect

def preprocess_image_for_ocr(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2)
    return binary

def clean_ocr_text(raw_text):
    text = raw_text
    text = text.replace("1l4", "114").replace("ll4", "114")
    text = text.replace("Acetarninophen", "Acetaminophen")
    text = text.replace("每大四次", "每天四次")
    return text

def run_ocr_thread(warped_image, timestamp):
    global is_processing, last_ocr_result
    is_processing = True
    try:
        processed_img = preprocess_image_for_ocr(warped_image)
        cv2.imwrite(os.path.join(REPROCESSED_DIR, f"proc_{timestamp}.jpg"), processed_img)
        
        result = reader.readtext(processed_img, detail=0)
        final_text = clean_ocr_text("\n".join(result))
        
        with open(os.path.join(OCR_RESULTS_DIR, f"ocr_{timestamp}.txt"), 'w', encoding='utf-8') as f:
            f.write(final_text)
            
        last_ocr_result = "Scan Saved!"
        print(f"\n--- OCR SUCCESS ---\n{final_text[:50]}...\n")
    except Exception as e:
        print(f"OCR Error: {e}")
        last_ocr_result = "Error"
    finally:
        is_processing = False

def process_document_crop(image, mask_points):
    try:
        contour = np.array(mask_points, dtype=np.int32)
        rect = cv2.minAreaRect(contour)
        
        # --- FIX IS HERE ---
        # Old: box = np.int0(cv2.boxPoints(rect))
        # New: Use np.int32 instead
        box = np.int32(cv2.boxPoints(rect))
        # -------------------

        ordered_pts = order_points(box.reshape(4, 2))
        dst = np.array([[0,0],[TARGET_WIDTH-1,0],[TARGET_WIDTH-1,TARGET_HEIGHT-1],[0,TARGET_HEIGHT-1]], dtype="float32")
        M = cv2.getPerspectiveTransform(ordered_pts, dst)
        warped = cv2.warpPerspective(image, M, (TARGET_WIDTH, TARGET_HEIGHT))
        
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # Save for debugging
        cv2.imwrite(os.path.join(REPROCESSED_DIR, f"raw_{ts}.jpg"), warped)
        
        # Start OCR thread
        threading.Thread(target=run_ocr_thread, args=(warped, ts)).start()
        
    except Exception as e:
        print(f"Warp Error: {e}")

# --- Main Execution with Pyplot ---
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model {MODEL_PATH} not found.")
        return
        
    model = YOLO(MODEL_PATH)
    os.makedirs(REPROCESSED_DIR, exist_ok=True)
    os.makedirs(OCR_RESULTS_DIR, exist_ok=True)

    # 1. Camera Setup
    cap = cv2.VideoCapture(2) # or 1
    if not cap.isOpened(): cap = cv2.VideoCapture(1)
    if not cap.isOpened(): return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 2. Matplotlib "Force Open" Setup
    plt.ion() # Interactive Mode ON
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create an empty image container. We will update this object's data later.
    # This is much faster than calling imshow() every loop.
    empty_img = np.zeros((h, w, 3), dtype='uint8')
    im_display = ax.imshow(empty_img) 
    
    # Remove axes ticks for cleaner look
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Prescription Scanner (Close window to exit)")

    # Zone Calc
    zh = int(h * ZONE_SCALE_HEIGHT)
    zw = int(zh * PORTRAIT_ASPECT_RATIO)
    zx1, zy1 = int((w - zw)/2), int((h - zh)/2)
    zx2, zy2 = zx1 + zw, zy1 + zh

    countdown_start = None
    frames_cooldown = 0
    
    print("Starting Matplotlib Feed...")

    while True:
        # Check if window was closed manually
        if not plt.fignum_exists(fig.number):
            break

        ret, frame = cap.read()
        if not ret: break
        
        # Copy for drawing
        draw_frame = frame.copy()
        
        # Inference
        results = model(frame, verbose=False, conf=0.6)
        
        doc_detected = False
        best_mask = None
        
        if results[0].masks:
            for box, mask in zip(results[0].boxes, results[0].masks):
                x1,y1,x2,y2 = box.xyxy[0].int().tolist()
                cx, cy = (x1+x2)//2, (y1+y2)//2
                
                if (zx1 < cx < zx2) and (zy1 < cy < zy2):
                    if (x2-x1) >= (zw * FIT_PERCENTAGE) and (y2-y1) >= (zh * FIT_PERCENTAGE):
                        doc_detected = True
                        best_mask = mask.xy[0]
                        break

        # UI Logic
        color_bgr = (0, 255, 0)
        if frames_cooldown > 0:
            frames_cooldown -= 1
            color_bgr = (128, 128, 128)
        elif doc_detected:
            color_bgr = (0, 0, 255)
            if countdown_start is None:
                countdown_start = datetime.now()
            else:
                elapsed = (datetime.now() - countdown_start).total_seconds()
                if elapsed >= 3:
                    process_document_crop(frame, best_mask)
                    frames_cooldown = CAPTURE_COOLDOWN_FRAMES
                    countdown_start = None
                else:
                    cv2.putText(draw_frame, str(3 - int(elapsed)), (zx1+20, zy1+100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 4, (0,0,255), 8)
        else:
            countdown_start = None

        # Draw Rectangle
        cv2.rectangle(draw_frame, (zx1, zy1), (zx2, zy2), color_bgr, 2)
        
        # Draw Status Text
        status_text = "Scanning..." if is_processing else last_ocr_result
        cv2.putText(draw_frame, status_text, (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # --- Matplotlib Rendering ---
        # OpenCV uses BGR, Matplotlib uses RGB. Convert it!
        rgb_frame = cv2.cvtColor(draw_frame, cv2.COLOR_BGR2RGB)
        
        # Update the existing image object
        im_display.set_data(rgb_frame)
        
        # Small pause to let the GUI event loop process the draw event
        plt.pause(0.001)

    cap.release()
    plt.close()
    print("Program Ended.")

if __name__ == "__main__":
    main()