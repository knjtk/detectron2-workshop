import cv2

image_path = "source/landscape.jpg"
image = cv2.imread(image_path) # image read

print(image.shape)
cv2.imshow("pycnn02.py", image) # image show

cv2.waitKey(0)
cv2.destroyAllWindows()
