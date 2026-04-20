from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("/home/tusharautade/Downloads/guns.yolov11/runs/detect/GunDetection/optimized_speed_run/weights/best.pt")

# Open video
cap = cv2.VideoCapture("/home/tusharautade/Downloads/videoplayback (1).mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference
    results = model(frame)

    # Plot results
    annotated_frame = results[0].plot()

    # Show
    cv2.imshow("Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()