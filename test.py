import cv2

camera_indices = []
for index in range(10):  # Check up to 10 camera indices (adjust as needed)
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        camera_indices.append(index)
        cap.release()

print("Camera indices:", camera_indices)