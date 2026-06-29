import cv2
import face_recognition
import os
from datetime import datetime

# Path of dataset folder
path = 'dataset'
images = []
classNames = []

# Load images
for img_name in os.listdir(path):
    img = cv2.imread(f'{path}/{img_name}')
    
    if img is None:
        print(f"❌ Image not loaded: {img_name}")
        continue
    
    images.append(img)
    classNames.append(os.path.splitext(img_name)[0])

print("Loaded Images:", classNames)

# Encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        
        if len(encodes) > 0:
            encodeList.append(encodes[0])
        else:
            print("⚠️ Face not found in one image")
    
    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete ✅")

# Mark attendance
def markAttendance(name):
    with open('Attendance.csv', 'a+') as f:
        f.seek(0)
        data = f.readlines()
        nameList = []

        for line in data:
            entry = line.split(',')
            nameList.append(entry[0])

        if name not in nameList:
            now = datetime.now()
            timeString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{timeString}')

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        print("❌ Camera not working")
        break

    # Resize for faster processing
    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall)
    encodesCurFrame = face_recognition.face_encodings(imgSmall, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        import numpy as np
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.rectangle(img, (x1,y2-35), (x2,y2), (0,255,0), cv2.FILLED)
            cv2.putText(img, name, (x1+6,y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)

            markAttendance(name)

    cv2.imshow('Webcam', img)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()