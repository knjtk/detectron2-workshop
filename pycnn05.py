import cv2

image_path = "source/dingo.jpg"
image = cv2.imread(image_path)

# Bounding Box
cv2.rectangle(image, (140, 169), (865, 651), (0, 255, 0), 5)

# Label
text = "Dingo 98%"
fontFace = cv2.FONT_HERSHEY_COMPLEX
fontScale = 1
thickness = 1

(w, h), baseline = cv2.getTextSize(text, fontFace, fontScale, thickness)
cv2.rectangle(image, (140, 169-h-baseline), (140+w, 169), (0, 255, 0), -1)
cv2.putText(image, text, (140, 169-baseline), fontFace, fontScale, (0, 0, 0), thickness)

cv2.imshow("pycnn05.py", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
