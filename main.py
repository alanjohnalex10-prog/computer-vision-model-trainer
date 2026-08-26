import sys, cv2
import numpy as np
import tensorflow as tf
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QLineEdit, QListWidget, QProgressBar
)
from PyQt5.QtCore import QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

# ---------------- CONFIG ----------------
IMG_SIZE = 224
MAX_IMAGES = 300

# ---------------- TRAINER THREAD ----------------
class TrainerThread(QThread):
    finished = pyqtSignal(object)

    def __init__(self, images, labels, num_classes):
        super().__init__()
        self.images = images
        self.labels = labels
        self.num_classes = num_classes

    def run(self):
        X = np.array(self.images) / 255.0
        y = np.array(self.labels)

        base = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights="imagenet"
        )
        base.trainable = False

        model = tf.keras.Sequential([
            base,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(self.num_classes, activation="softmax")
        ])

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        model.fit(X, y, epochs=8, batch_size=8, verbose=1)
        self.finished.emit(model)
        tf.keras.backend.clear_session()

# ---------------- MAIN APP ----------------
class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stable Teachable App — Made by Alan")
        self.setGeometry(200, 100, 900, 600)

        self.cap = cv2.VideoCapture(0)
        self.frame = None
        self.model = None

        self.classes = []
        self.images = []
        self.labels = []

        # UI
        self.cam = QLabel()
        self.cam.setFixedSize(640, 480)

        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText("Class name")

        self.add_class = QPushButton("Add Class")
        self.capture = QPushButton("Capture")
        self.train = QPushButton("Train")
        self.predict = QPushButton("Start Prediction")

        self.class_list = QListWidget()
        self.pred_label = QLabel("Prediction: None")
        self.conf = QProgressBar()

        self.add_class.clicked.connect(self.add_class_fn)
        self.capture.clicked.connect(self.capture_fn)
        self.train.clicked.connect(self.train_fn)
        self.predict.clicked.connect(self.start_prediction)

        right = QVBoxLayout()
        right.addWidget(self.class_input)
        right.addWidget(self.add_class)
        right.addWidget(self.class_list)
        right.addWidget(self.capture)
        right.addWidget(self.train)
        right.addWidget(self.predict)
        right.addWidget(self.pred_label)
        right.addWidget(self.conf)

        main = QHBoxLayout(self)
        main.addWidget(self.cam)
        main.addLayout(right)

        # Camera timer (ONLY camera read)
        self.cam_timer = QTimer()
        self.cam_timer.timeout.connect(self.update_camera)
        self.cam_timer.start(30)

        # Prediction timer (throttled)
        self.pred_timer = QTimer()
        self.pred_timer.timeout.connect(self.predict_frame)

    # ---------------- CAMERA ----------------
    def update_camera(self):
        ret, frame = self.cap.read()
        if ret:
            self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = QImage(self.frame, self.frame.shape[1], self.frame.shape[0],
                         QImage.Format_RGB888)
            self.cam.setPixmap(QPixmap.fromImage(img))

    # ---------------- CLASS ----------------
    def add_class_fn(self):
        name = self.class_input.text().strip()
        if name and name not in self.classes:
            self.classes.append(name)
            self.class_list.addItem(name)
        self.class_input.clear()

    # ---------------- CAPTURE ----------------
    def capture_fn(self):
        idx = self.class_list.currentRow()
        if idx == -1 or self.frame is None:
            return
        img = cv2.resize(self.frame, (IMG_SIZE, IMG_SIZE))
        self.images.append(img)
        self.labels.append(idx)

        if len(self.images) > MAX_IMAGES:
            self.images.pop(0)
            self.labels.pop(0)

    # ---------------- TRAIN ----------------
    def train_fn(self):
        if len(self.classes) < 2:
            return

        self.train.setEnabled(False)
        self.trainer = TrainerThread(self.images, self.labels, len(self.classes))
        self.trainer.finished.connect(self.training_done)
        self.trainer.start()

    def training_done(self, model):
        self.model = model
        self.train.setEnabled(True)
        print("Training finished")

    # ---------------- PREDICT ----------------
    def start_prediction(self):
        if self.model is None:
            return
        self.pred_timer.start(400)

    def predict_frame(self):
        if self.frame is None:
            return
        img = cv2.resize(self.frame, (IMG_SIZE, IMG_SIZE)) / 255.0
        pred = self.model.predict(img[np.newaxis, ...], verbose=0)
        idx = np.argmax(pred)
        conf = int(pred[0][idx] * 100)
        self.pred_label.setText(f"Prediction: {self.classes[idx]}")
        self.conf.setValue(conf)

# ---------------- RUN ----------------
app = QApplication(sys.argv)
win = App()
win.show()
sys.exit(app.exec_())
