from flask import Flask, Response, render_template
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# Load model
model = YOLO("my_model.pt")
print("Class model:", model.names)

# Kalori buah dan sayur
nutrition_data = {
    "buah-naga": {"calories": 60},
    "buah-pisang": {"calories": 105},
    "buah-jeruk": {"calories": 53},
    "buah-apel": {"calories": 52},
    "sayur-wortel": {"calories": 41},
    "sayur-labu siam": {"calories": 19},
    "sayur-mentimun": {"calories": 15},
    "sayur-tomat": {"calories": 20}
}

# Kamera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

def generate():

    while True:

        success, frame = cap.read()

        if not success:
            break

        results = model(frame, conf=0.5)

        annotated_frame = results[0].plot()

        total_items = 0
        total_calories = 0

        if results[0].boxes is not None:

            for box in results[0].boxes:

                cls_id = int(box.cls[0])
                label = model.names[cls_id].lower()

                print("Terdeteksi:", label)

                if label in nutrition_data:

                    total_items += 1
                    total_calories += nutrition_data[label]["calories"]

        # Panel informasi
        cv2.rectangle(annotated_frame,(10,10),(450,120),(0,0,0),-1)

        cv2.putText(
            annotated_frame,
            f"Jumlah buah/sayur: {total_items}",
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Total kalori / 100gram: {total_calories} kcal",
            (20,90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

        ret, buffer = cv2.imencode('.jpg', annotated_frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect')
def detect():
    return render_template('detect.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000,debug=True)