from ultralytics import YOLO
import cv2


model = YOLO("yolov8s.pt")  


image_path = "input.jpg"   
img = cv2.imread(image_path)

results = model(img)

count = len(results[0].boxes)
print("Total objects detected:", count)


annotated_img = results[0].plot()

cv2.imshow("Detection Output", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
