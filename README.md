# Real-Time Driver Drowsiness Detection System

A real-time computer vision system in Python that monitors eye closure using 68 facial landmarks and **Eye Aspect Ratio (EAR)** to detect driver fatigue and trigger visual and audio alerts.

## How It Works
1. Captures live frames using **OpenCV** (`cv2.VideoCapture`) and converts them to grayscale.
2. Detects faces via `dlib`'s frontal face detector and locates 68 facial landmarks using `shape_predictor_68_face_landmarks.dat`.
3. Calculates the **Eye Aspect Ratio (EAR)** for both eyes from vertical and horizontal eye landmark distances:
   $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
4. Tracks consecutive frames where `EAR < ear_thresh` (`0.30` by default). When closed eyes persist for `ear_frames` (`48` consecutive frames by default), it displays **`DROWSINESS DETECTED`** and triggers an audio alert.

## Tech Stack
- **Python**
- **OpenCV** (`opencv-python`)
- **dlib** & **imutils**
- **SciPy** & **NumPy**

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/Jai-chandra/Drowsiness-Detection-.git](https://github.com/Jai-chandra/Drowsiness-Detection-.git)
   cd Drowsiness-Detection-
