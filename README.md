# AI Object Manipulation Tracker

An interactive real-time computer vision project that allows users to "grab" objects from their webcam feed using hand gestures (pinches), and either move or copy them around the screen in an augmented reality manner.

## Features

- **Object Segmentation:** Real-time instance segmentation using YOLOv8 (`yolov8s-seg`).
- **Hand Gesture Recognition:** MediaPipe detects pinches to allow the user to manually select and grab objects.
- **Copy / Move Modes:** You can either clone an object or digitally "move" it, which visually removes it from its original spot.
- **Realistic Blending:** Moved objects feature soft feathered edges, drop shadows, and automatic color/lightness matching to blend seamlessly onto the new background region.
- **Background Inpainting:** Uses OpenCV's TELEA inpainting algorithm mixed with clean background median captures to realistically map the background where objects used to be.

## Requirements

- Python 3.8+
- `opencv-python`
- `ultralytics`
- `mediapipe`
- `numpy`

## Installation

1. Clone this repository.
2. Install the required dependencies:

```bash
pip install opencv-python ultralytics mediapipe numpy
```

## Usage

1. Run the main script:
```bash
python test1.py
```
2. Make sure you have a webcam connected.
3. **Important:** Step out of the frame for 2 seconds when starting so the program can capture a clear, clean background for the background inpainting fallback.
4. Use a pinching motion on and drag a component within the "MOVE" or "COPY" boxes near the top left of the screen to change modes.
5. Pinch near a detected object on screen and drag to move or copy it around the augmented space.
6. Press `R` to reset the screen, `B` to recapture your background image, or `ESC` to quit.
