import cv2


BRIGHT_GREEN = (102, 255, 0)  # OpenCV uses BGR, this is #00FF66.
WINDOW_NAME = "Security Camera - Face Detection"


def draw_corner_brackets(frame, x, y, width, height, color=BRIGHT_GREEN):
    """Draw clean futuristic brackets around a detected face."""
    thickness = 2
    line_length = max(18, min(width, height) // 4)

    # Top-left corner
    cv2.line(frame, (x, y), (x + line_length, y), color, thickness)
    cv2.line(frame, (x, y), (x, y + line_length), color, thickness)

    # Top-right corner
    cv2.line(frame, (x + width, y), (x + width - line_length, y), color, thickness)
    cv2.line(frame, (x + width, y), (x + width, y + line_length), color, thickness)

    # Bottom-left corner
    cv2.line(frame, (x, y + height), (x + line_length, y + height), color, thickness)
    cv2.line(frame, (x, y + height), (x, y + height - line_length), color, thickness)

    # Bottom-right corner
    cv2.line(frame, (x + width, y + height), (x + width - line_length, y + height), color, thickness)
    cv2.line(frame, (x + width, y + height), (x + width, y + height - line_length), color, thickness)


def draw_guide_lines(frame, x, y, width, height, color=BRIGHT_GREEN):
    """Draw subtle horizontal and vertical guides inside the face area."""
    thickness = 1
    center_x = x + width // 2
    center_y = y + height // 2
    padding_x = max(8, width // 10)
    padding_y = max(8, height // 10)

    cv2.line(frame, (x + padding_x, center_y), (x + width - padding_x, center_y), color, thickness)
    cv2.line(frame, (center_x, y + padding_y), (center_x, y + height - padding_y), color, thickness)


def draw_center_marker(frame, x, y, width, height, color=BRIGHT_GREEN):
    """Draw a small center marker for a security camera feel."""
    center_x = x + width // 2
    center_y = y + height // 2
    marker_size = 5
    thickness = 1

    cv2.line(frame, (center_x - marker_size, center_y), (center_x + marker_size, center_y), color, thickness)
    cv2.line(frame, (center_x, center_y - marker_size), (center_x, center_y + marker_size), color, thickness)
    cv2.circle(frame, (center_x, center_y), 2, color, -1)


def draw_face_overlay(frame, face):
    """Draw the full green detection overlay for one face."""
    x, y, width, height = face
    draw_corner_brackets(frame, x, y, width, height)
    draw_guide_lines(frame, x, y, width, height)
    draw_center_marker(frame, x, y, width, height)


def draw_status_text(frame, face_count):
    """Display simple security camera status information."""
    label = "FACE DETECTED" if face_count > 0 else "SCANNING"
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(frame, label, (20, 35), font, 0.8, BRIGHT_GREEN, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Faces: {face_count}", (20, 68), font, 0.7, BRIGHT_GREEN, 2, cv2.LINE_AA)


def main():
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(face_cascade_path)

    if face_detector.empty():
        print("Error: Could not load Haar Cascade face detector.")
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access the webcam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        success, frame = camera.read()

        if not success:
            print("Error: Could not read from the webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.equalizeHist(gray_frame)

        faces = face_detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        for face in faces:
            draw_face_overlay(frame, face)

        draw_status_text(frame, len(faces))
        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
