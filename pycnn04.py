import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
print("height:", height)
print("width:", width)

while cap.isOpened():
    ret, image = cap.read()

    if not ret: break

    image = cv2.flip(image, 1)

    cv2.imshow("pycnn04.py", image)

    key = cv2.waitKey(1)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
