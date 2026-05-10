import cv2

print("Scanning for cameras...")
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(f"✅ Camera found at index {i}")
        ret, frame = cap.read()
        if ret:
            print(f"   - Frame captured! Resolution: {frame.shape}")
        else:
            print("   - But failed to grab a frame.")
        cap.release()
    else:
        print(f"❌ No camera at index {i}")