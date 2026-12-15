# Real-Time Driver Drowsiness Detection System

A real-time computer vision system in Python that monitors eye closure using 68 facial landmarks and **Eye Aspect Ratio (EAR)** to detect driver fatigue and trigger visual and audio alerts.

## How It Works
1. Captures live frames using **OpenCV** (`cv2.VideoCapture`) and converts them to grayscale.
2. Detects faces via `dlib`'s frontal face detector and locates 68 facial landmarks using `shape_predictor_68_face_landmarks.dat`.
3. Calculates the **Eye Aspect Ratio (EAR)** for both eyes from vertical and horizontal eye landmark distances:
   $$\text{EAR} = \frac{\Vert{}p_2 - p_6\Vert{} + \Vert{}p_3 - p_5\Vert{}}{2 \Vert{}p_1 - p_4\Vert{}}$$
4. Tracks consecutive frames where `EAR < ear_thresh` (`0.30` by default). When closed eyes persist for `ear_frames` (`48` consecutive frames by default), it displays **`DROWSINESS DETECTED`** and triggers an audio alert.

## Tech Stack
- **Python**
- **OpenCV** (`opencv-python`)
- **dlib** & **imutils**
- **SciPy** & **NumPy**

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/Jai-chandra/real-time-drowsiness-detection.git](https://github.com/Jai-chandra/real-time-drowsiness-detection.git)
   cd real-time-drowsiness-detection
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Download `shape_predictor_68_face_landmarks.dat` and place it in the project root folder.
5. Run the script:
   ```bash
   python drowsiness_detector.py
   ```
   Optional flags:
   - `--camera 2` (use an external webcam index if `0` is not your target camera)
   - `--ear-thresh 0.30` (adjust EAR threshold)
   - `--ear-frames 48` (adjust consecutive frame count before alert)
   - Press **`q`** to quit.

## Sample Output
- **Normal / Alert State (`assets/1.png`):** Eyes open with contours tracked in real time and no drowsiness warning.

![Alert Eye Tracking](assets/1.png)

- **Drowsiness Detected (`assets/2.png` – `assets/5.png`):** Sustained eye closure across consecutive frames triggers the `DROWSINESS DETECTED` warning and audio alarm.

| Frame 2 | Frame 3 | Frame 4 | Frame 5 |
| :---: | :---: | :---: | :---: |
| ![Drowsiness Detected 2](assets/2.png) | ![Drowsiness Detected 3](assets/3.png) | ![Drowsiness Detected 4](assets/4.png) | ![Drowsiness Detected 5](assets/5.png) |
