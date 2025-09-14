import cv2
import face_recognition

# Load a known image and encode it
known_image = face_recognition.load_image_file("known_person.jpg")
known_encoding = face_recognition.face_encodings(known_image)[0]

# Start webcam
video = cv2.VideoCapture(0)

print("✅ Webcam started. Press 'Q' to quit.")

# Keep track of last detected name
last_detected = None

while True:
    ret, frame = video.read()
    if not ret:
        print("❌ Failed to grab frame from webcam")
        break

    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()

    # Detect faces
    locations = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=locations)

    for (top, right, bottom, left), face_encoding in zip(locations, encodings):
        matches = face_recognition.compare_faces([known_encoding], face_encoding)
        name = "Unknown"

        if True in matches:
            name = "Known Person"

        # 👉 Only print if detection changes (new person)
        if name != last_detected:
            print(f"Detected: {name}")
            last_detected = name

        # Draw on webcam window
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show webcam window
    cv2.imshow("Face Recognition Demo", frame)

    # Quit on pressing Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting program...")
        break

video.release()
cv2.destroyAllWindows()

