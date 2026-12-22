# AI Rock-Paper-Scissors

A rock-paper-scissors game that recognises your hand gesture from the webcam with a trained TensorFlow model. Play a round against the computer in the browser, or watch live predictions in a desktop window.

## Features

- **Web game (`app.py`):** the page captures a webcam frame, the server predicts the gesture and plays a random move against it
- **Live view (`main.py`):** an OpenCV window with real-time predictions
- Returns the predicted move and the model's confidence

## Tech stack

Python, TensorFlow/Keras, FastAPI, OpenCV, Jinja2

## How to run

```bash
pip install fastapi uvicorn tensorflow tf_keras opencv-python numpy jinja2 python-multipart
uvicorn app:app --host 0.0.0.0 --port 8000    # then open http://localhost:8000
python main.py                                 # live webcam window, ESC to quit
```

`tf_keras` is listed because both scripts ask TensorFlow for the legacy Keras loader.

## Notes

- **Coursework:** AI/ML assignment.
- The model in `model.savedmodel/` takes 224×224 images. The training data and accuracy figures aren't included.
