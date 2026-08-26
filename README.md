# Stable Teachable App

A desktop "teachable machine" built with PyQt5, OpenCV, and TensorFlow. Capture webcam images for custom classes, train a lightweight classifier on top of MobileNetV2, and run live predictions from your camera feed.

## Features

- Live webcam preview
- Define your own classes on the fly
- Capture training images per class with one click
- Train a transfer-learning model (MobileNetV2 + dense softmax head) in a background thread
- Real-time prediction with a confidence bar

## Requirements

- Python 3.8+
- A webcam

Install dependencies:

```bash
pip install opencv-python numpy tensorflow PyQt5
```

## Usage

1. Run the app:
   ```bash
   python main.py
   ```
2. Type a class name and click **Add Class** (repeat for each class, at least 2 needed).
3. Select a class in the list, point the camera, and click **Capture** several times to collect sample images.
4. Click **Train** to fit the model (runs in the background; UI stays responsive).
5. Once training finishes, click **Start Prediction** to see live predictions with a confidence score.

## Notes / Known Limitations

- Training data is kept in memory only — nothing is saved to disk, so classes/images are lost when the app closes.
- `MAX_IMAGES` (300) is a shared cap across *all* classes combined, not per class.
- Prediction runs on the main UI thread and may briefly stall the interface on slower machines.
- The camera and timers are not explicitly released on close; force-quitting may leave the camera resource held briefly.

## Project Structure

```
app.py    # Entire application (UI, camera loop, training thread, prediction loop)
```

## Credits

Made by Alan.
