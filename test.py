import cv2
import os
from datetime import datetime
from ultralytics import YOLO
import numpy as np

# --- Configuration ---
# MUST BE A SEGMENTATION MODEL (e.g., yolov8n-seg.pt trained on polygons)
MODEL_PATH = 'prescription_best_100_epo.pt'

# Check model path
if not os.path.exists(MODEL_PATH):
    print(f"Could not find model at {MODEL_PATH}")
    MODEL_PATH = 'best.pt'
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found. Make sure you have a YOLOv8-seg model.")
        exit()

SAVE_DIR = 'captured_documents'
REPROCESSED_DIR = os.path.join(SAVE_DIR, 'scanned_results')

# Vertical Zone Settings (Portrait Mode)
ZONE_SCALE_HEIGHT = 0.8 # 80% of screen height
PORTRAIT_ASPECT_RATIO = 3.0 / 4.0 # 3:4 Ratio

# Settings
CAPTURE_COOLDOWN_FRAMES = 50 
FIT_PERCENTAGE = 0.90 # Document must fill 90% of the zone width/height
TARGET_WIDTH = 1000 # Width of the final scanned image
TARGET_HEIGHT = int(TARGET_WIDTH / PORTRAIT_ASPECT_RATIO)
# --- End Configuration ---


def order_points(pts):
    """
    Orders coordinates: top-left, top-right, bottom-right, bottom-left.
    This is required for perspective transform.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # Top-right
    rect[3] = pts[np.argmax(diff)] # Bottom-left
    return rect

def reprocess_with_segmentation(image, mask_points, output_dir):
    """
    Uses the YOLO segmentation mask to straighten the document.
    """
    try:
        # 1. Convert mask points to a standard numpy contour
        contour = np.array(mask_points, dtype=np.int32)
        
        # 2. Approximate the contour to a rectangle (4 points)
        # We iterate to find the best epsilon that gives us 4 corners
        peri = cv2.arcLength(contour, True)
        approx = None
        
        # Try different precision levels to find exactly 4 corners
        for eps in [0.02, 0.05, 0.1]: 
            temp_approx = cv2.approxPolyDP(contour, eps * peri, True)
            if len(temp_approx) == 4:
                approx = temp_approx
                break
        
        # Fallback: If we can't find 4 points, use the bounding rect of the mask
        # (This won't fix perspective, but it will crop correctly)
        if approx is None or len(approx) != 4:
            print("Warning: Could not find 4 distinct corners. Using bounding box crop.")
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            approx = np.int0(box)

        # 3. Order the points (TL, TR, BR, BL)
        pts = approx.reshape(4, 2)
        ordered_pts = order_points(pts)

        # 4. Define the destination size (The "Scanned" view)
        dst = np.array([
            [0, 0],
            [TARGET_WIDTH - 1, 0],
            [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
            [0, TARGET_HEIGHT - 1]], dtype="float32")

        # 5. Apply the Perspective Transform (The "Scan" effect)
        M = cv2.getPerspectiveTransform(ordered_pts, dst)
        warped = cv2.warpPerspective(image, M, (TARGET_WIDTH, TARGET_HEIGHT))

        # 6. Save result
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        filename = f"scanned_{timestamp}.jpg"
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, warped)
        print(f"✅ Success! Scanned document saved to: {filepath}")
        return filepath

    except Exception as e:
        print(f"Error processing segmentation mask: {e}")
        return None


def main():
    print(f"Loading Segmentation Model from {MODEL_PATH}...")
    # Load model (Segmentation)
    model = YOLO(MODEL_PATH)

    # Setup folders
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(REPROCESSED_DIR, exist_ok=True)

    # Setup Camera
    cap = cv2.VideoCapture(3, cv2.CAP_DSHOW) # Change index if needed (0, 1, etc.)
    if not cap.isOpened():
        print("Error: Webcam not found.")
        return

    # Get resolution
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define Detection Zone (Vertical 3:4)
    zone_height = int(frame_height * ZONE_SCALE_HEIGHT)
    zone_width = int(zone_height * PORTRAIT_ASPECT_RATIO)
    
    # Safety check if zone is too big
    if zone_width > frame_width:
        zone_width = int(frame_width * 0.9)
        zone_height = int(zone_width / PORTRAIT_ASPECT_RATIO)

    # Calculate Zone Coordinates (Center Screen)
    zone_x1 = int((frame_width - zone_width) / 2)
    zone_y1 = int((frame_height - zone_height) / 2)
    zone_x2 = zone_x1 + zone_width
    zone_y2 = zone_y1 + zone_height
    
    zone_center_x = zone_x1 + (zone_width // 2)
    zone_center_y = zone_y1 + (zone_height // 2)

    # Variables
    countdown_start_time = None
    frames_since_last_capture = 0
    
    # We need to store the specific mask logic for the countdown
    target_mask_points = None
    
    print("System Ready. Align document in green frame.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Cooldown timer
        if frames_since_last_capture > 0:
            frames_since_last_capture -= 1

        # 1. INFERENCE
        # Note: stream=False is safer for simple loops
        results = model(frame, verbose=False, conf=0.80) 
        
        # Draw results for user feedback
        plotted_frame = results[0].plot()
        
        # State for this frame
        document_is_ready = False
        best_mask = None
        
        # 2. CHECK DETECTIONS
        # Ensure we actually have masks (segmentation model check)
        if results[0].masks is not None:
            
            # Iterate through detected objects
            # zip(boxes, masks) lets us use the box for the trigger logic
            # and the mask for the processing logic.
            for box, mask in zip(results[0].boxes, results[0].masks):
                
                # Get box coordinates for the "Fit" logic
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                
                # Check 1: Is center of object inside the zone?
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                in_zone = (zone_x1 < cx < zone_x2) and (zone_y1 < cy < zone_y2)
                
                if not in_zone:
                    continue

                # Check 2: Does it fill the frame? (Fit Percentage)
                box_w = x2 - x1
                box_h = y2 - y1
                
                width_fits = box_w >= (zone_width * FIT_PERCENTAGE)
                height_fits = box_h >= (zone_height * FIT_PERCENTAGE)

                if width_fits and height_fits:
                    document_is_ready = True
                    # Extract the raw mask coordinates (polygon)
                    # xy gives a list of points [[x,y], [x,y]...]
                    best_mask = mask.xy[0] 
                    break

        # 3. CAPTURE LOGIC (Countdown)
        
        # START Countdown
        if document_is_ready and countdown_start_time is None and frames_since_last_capture == 0:
            countdown_start_time = datetime.now()
            target_mask_points = best_mask
            print("Document aligned! Starting countdown...")

        # PROCESS Countdown
        if countdown_start_time is not None:
            if not document_is_ready:
                # Abort if user moves document
                countdown_start_time = None
                target_mask_points = None
                print("Aborted: Document moved.")
            else:
                # Calculate time left
                elapsed = (datetime.now() - countdown_start_time).total_seconds()
                count_val = 3 - int(elapsed)
                
                # Draw large countdown number
                cv2.putText(plotted_frame, str(count_val), (zone_center_x-30, zone_center_y+30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (0,0,255), 8)
                
                # TRIGGER Capture
                if elapsed >= 3:
                    # Reset trackers
                    frames_since_last_capture = CAPTURE_COOLDOWN_FRAMES
                    countdown_start_time = None
                    
                    # Save Raw
                    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
                    raw_path = os.path.join(SAVE_DIR, f"raw_{ts}.jpg")
                    cv2.imwrite(raw_path, frame)
                    
                    # --- REPROCESS USING MASK ---
                    # We pass the raw frame and the mask points we tracked
                    print("Processing Scan...")
                    reprocess_with_segmentation(frame, target_mask_points, REPROCESSED_DIR)
                    
                    target_mask_points = None

        # 4. UI DRAWING
        # Visual Feedback: Green = Ready, White = Wait/Process, Red = Countdown
        if countdown_start_time is not None:
            zone_color = (255, 255, 255) # White flash/active
        elif frames_since_last_capture > 0:
            zone_color = (200, 200, 200) # Gray cooldown
        else:
            zone_color = (0, 255, 0) # Green ready

        cv2.rectangle(plotted_frame, (zone_x1, zone_y1), (zone_x2, zone_y2), zone_color, 2)
        cv2.putText(plotted_frame, "Scan Zone", (zone_x1 + 10, zone_y1 + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone_color, 2)

        cv2.imshow("Smart Scanner (Seg)", plotted_frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()