import cv2
import os
import time
from datetime import datetime
from ultralytics import YOLO
import numpy as np
import easyocr
import matplotlib.pyplot as plt
from IPython.display import clear_output

# --- Configuration ---
MODEL_PATH = 'prescription_best_100_epo.pt'

if not os.path.exists(MODEL_PATH):
    if os.path.exists('best.pt'):
        MODEL_PATH = 'best.pt'
    else:
        print("Error: Model not found.")
        exit()

SAVE_DIR = 'captured_documents'
REPROCESSED_DIR = os.path.join(SAVE_DIR, 'scanned_results')
OCR_RESULTS_DIR = os.path.join(SAVE_DIR, 'ocr_results')

# Settings
ZONE_SCALE_HEIGHT = 0.8
PORTRAIT_ASPECT_RATIO = 3.0 / 4.0
CAPTURE_COOLDOWN_FRAMES = 50
FIT_PERCENTAGE = 0.90
TARGET_WIDTH = 1000
TARGET_HEIGHT = int(TARGET_WIDTH / PORTRAIT_ASPECT_RATIO)

# Initialize OCR
print("Initializing OCR...")
reader = easyocr.Reader(['en', 'ch_tra'], gpu=True)
print("Done.")

# --- Helper Functions ---
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]; rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]; rect[3] = pts[np.argmax(diff)]
    return rect

def reprocess_and_ocr(image, mask_points):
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

        ordered_pts = order_points(approx.reshape(4, 2))
        dst = np.array([[0,0],[TARGET_WIDTH-1,0],[TARGET_WIDTH-1,TARGET_HEIGHT-1],[0,TARGET_HEIGHT-1]], dtype="float32")
        M = cv2.getPerspectiveTransform(ordered_pts, dst)
        warped = cv2.warpPerspective(image, M, (TARGET_WIDTH, TARGET_HEIGHT))
        
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        cv2.imwrite(os.path.join(REPROCESSED_DIR, f"scanned_{ts}.jpg"), warped)

        # OCR
        result = reader.readtext(warped, detail=0)
        text = "\n".join(result)
        with open(os.path.join(OCR_RESULTS_DIR, f"ocr_{ts}.txt"), 'w', encoding='utf-8') as f:
            f.write(text)
        
        print("\n" + "="*30)
        print("OCR RESULT:")
        print(text)
        print("="*30 + "\n")
    except Exception as e:
        print(f"Error: {e}")

def main():
    print("Loading Model...")
    model = YOLO(MODEL_PATH)
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(REPROCESSED_DIR, exist_ok=True)
    os.makedirs(OCR_RESULTS_DIR, exist_ok=True)

    # --- CAMERA SETUP ---
    # Try index 1 first, then 0
    cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera 1 failed, trying Camera 0...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("❌ ERROR: No camera detected at index 0 or 1.")
            return

    # Setup Zone
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    zh = int(h * ZONE_SCALE_HEIGHT)
    zw = int(zh * PORTRAIT_ASPECT_RATIO)
    if zw > w: zw = int(w * 0.9); zh = int(zw / PORTRAIT_ASPECT_RATIO)
    zx1 = int((w - zw)/2); zy1 = int((h - zh)/2)
    zx2 = zx1 + zw; zy2 = zy1 + zh

    countdown_start_time = None
    frames_since_last_capture = 0
    target_mask_points = None

    print("System Ready. Window should appear shortly...")

    # --- MATPLOTLIB SETUP ---
    plt.ion() # Interactive mode on
    fig, ax = plt.subplots(figsize=(8, 6))
    # Create an initial empty image container
    im_display = ax.imshow(np.zeros((h, w, 3), dtype='uint8'))
    plt.title("Prescription Scanner (Close window to quit)")
    
    while True:
        if not plt.fignum_exists(fig.number):
            break # Exit loop if window is closed

        ret, frame = cap.read()
        if not ret: break
        
        if frames_since_last_capture > 0:
            frames_since_last_capture -= 1

        # YOLO Inference
        results = model(frame, verbose=False, conf=0.80)
        plotted_frame = results[0].plot()
        
        # Detection Logic
        doc_ready = False
        best_mask = None
        if results[0].masks:
            for box, mask in zip(results[0].boxes, results[0].masks):
                x1,y1,x2,y2 = box.xyxy[0].int().tolist()
                cx, cy = (x1+x2)//2, (y1+y2)//2
                if (zx1 < cx < zx2) and (zy1 < cy < zy2):
                    if (x2-x1) >= zw*FIT_PERCENTAGE and (y2-y1) >= zh*FIT_PERCENTAGE:
                        doc_ready = True
                        best_mask = mask.xy[0]
                        break

        # Countdown Logic
        if doc_ready and not countdown_start_time and frames_since_last_capture == 0:
            countdown_start_time = datetime.now()
            target_mask_points = best_mask
        
        if countdown_start_time:
            if not doc_ready:
                countdown_start_time = None
                target_mask_points = None
            else:
                elapsed = (datetime.now() - countdown_start_time).total_seconds()
                cv2.putText(plotted_frame, str(3-int(elapsed)), (zx1+50, zy1+100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,255), 5)
                if elapsed >= 3:
                    frames_since_last_capture = 50
                    countdown_start_time = None
                    reprocess_and_ocr(frame, target_mask_points)
                    target_mask_points = None

        # Draw Zone
        color = (0,255,0) if not countdown_start_time else (0,0,255)
        cv2.rectangle(plotted_frame, (zx1, zy1), (zx2, zy2), color, 2)

        # --- DISPLAY WITH MATPLOTLIB ---
        # Convert BGR (OpenCV) to RGB (Matplotlib)
        rgb_frame = cv2.cvtColor(plotted_frame, cv2.COLOR_BGR2RGB)
        
        # Update the existing image data efficiently
        im_display.set_data(rgb_frame)
        
        # Pause briefly to let the GUI update
        plt.pause(0.001)

    cap.release()
    print("Script finished.")

if __name__ == "__main__":
    main()