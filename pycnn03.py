import cv2

video_path = "source/birds.mp4"
cap = cv2.VideoCapture(video_path)

height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
fps = cap.get(cv2.CAP_PROP_FPS)
print("height:", height)
print("width:", width)
print("FPS:", fps)

while True:
    ret, image = cap.read()
    
    if not ret:
        break

    cv2.imshow("pycnn03.py", image)

    delay = int(1000/fps)
    key = cv2.waitKey(delay)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
