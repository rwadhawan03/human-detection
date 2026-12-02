import cv2
import os
import datetime
import numpy as np

class HumanBodyDetection:
    def __init__(self, video_url):
        self.video_url = video_url
        self.net = cv2.dnn.readNetFromDarknet('yolo/yolov3.cfg', 'yolo/yolov3.weights')
        self.layers = self.net.getLayerNames()
        self.output_layers = [self.layers[i - 1] for i in self.net.getUnconnectedOutLayers()]
        self.conf_threshold = 0.5
        self.nms_threshold = 0.4

    def detect_and_record(self):
        cap = cv2.VideoCapture(self.video_url)

        if not cap.isOpened():
            print(f"Failed to open video stream: {self.video_url}")
            return

        output_dir = 'records'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Failed to retrieve frame. Reconnecting to the stream...")
                cap.release()
                cap = cv2.VideoCapture(self.video_url)
                if not cap.isOpened():
                    print(f"Failed to reconnect to the video stream: {self.video_url}")
                    break
                continue

            height, width, _ = frame.shape
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            self.net.setInput(blob)
            outs = self.net.forward(self.output_layers)

            class_ids = []
            confidences = []
            boxes = []

            for out_blob in outs:
                for detection in out_blob:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if class_id == 0 and confidence > self.conf_threshold:  # Class ID 0 is person in YOLO
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)

            if len(indexes) > 0:  # Human detected
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                output_file = os.path.join(output_dir, f"record_{timestamp}.mp4")
                out = cv2.VideoWriter(output_file, fourcc, cap.get(cv2.CAP_PROP_FPS), (width, height))
                print(f"Started recording: {output_file}")

                start_time = datetime.datetime.now()
                while (datetime.datetime.now() - start_time).total_seconds() < 5:
                    ret, frame = cap.read()
                    if not ret:
                        print("Failed to retrieve frame during recording.")
                        break
                    out.write(frame)

                out.release()
                print(f"Recording saved: {output_file}")


def main():
    video_url = "http://10.0.0.146:5000"
    detector = HumanBodyDetection(video_url)
    detector.detect_and_record()

if __name__ == "__main__":
    main()
