# PoseSense

A Python library for human pose detection and activity classification using MediaPipe. PoseSense provides an easy-to-use interface for detecting human poses from images or video streams and classifying activities such as sitting, lying down, standing, and squatting.

## Features

- Real-time pose detection using Google MediaPipe
- Activity classification (sitting, lying, standing, squatting)
- Customizable confidence thresholds
- Landmark smoothing for video streams
- Body angle calculations
- Batch processing capabilities
- Easy-to-use API for integration

## Installation

### Requirements

- Python 3.7 or higher
- OpenCV
- MediaPipe
- NumPy

### Install from PyPI

```bash
pip install pose-sense
```

### Install from Source

```bash
git clone https://github.com/proleak-innovation/pose-sense.git
cd pose-sense
pip install -r requirements.txt
pip install .
```

## Quick Start

### Basic Usage

```python
import cv2
from pose_sense import PoseDetector, ActivityClassifier

# Initialize detector and classifier
pose_detector = PoseDetector()
activity_classifier = ActivityClassifier()

# Load an image
image = cv2.imread('your_image.jpg')

# Detect pose
pose_result = pose_detector.detect_pose(image)

if pose_result:
    # Get body angles
    angles = pose_detector.get_body_angles(pose_result)
    
    # Classify activity
    classification = activity_classifier.classify_activity(pose_result, angles)
    
    print(f"Detected activity: {classification['activity']}")
    print(f"Confidence: {classification['confidence']}")
    
    # Draw pose on image
    annotated_image = pose_detector.draw_pose(image, pose_result)
    cv2.imshow('Result', annotated_image)
    cv2.waitKey(0)

# Clean up
pose_detector.close()
```

### Video Stream Processing

```python
import cv2
from pose_sense import PoseDetector, ActivityClassifier

pose_detector = PoseDetector()
activity_classifier = ActivityClassifier()

cap = cv2.VideoCapture(0)  # Use webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    pose_result = pose_detector.detect_pose(frame)
    
    if pose_result:
        angles = pose_detector.get_body_angles(pose_result)
        classification = activity_classifier.classify_activity(pose_result, angles)
        
        # Draw results
        annotated_frame = pose_detector.draw_pose(frame, pose_result)
        cv2.putText(annotated_frame, f"Activity: {classification['activity']}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Live Pose Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pose_detector.close()
```

## API Reference

### PoseDetector

The main class for pose detection using MediaPipe.

#### Constructor Parameters

- `static_image_mode` (bool): Whether to treat input as static images. Default: False
- `model_complexity` (int): Model complexity (0, 1, or 2). Default: 1
- `smooth_landmarks` (bool): Whether to smooth landmarks across frames. Default: True
- `min_detection_confidence` (float): Minimum confidence for pose detection. Default: 0.5
- `min_tracking_confidence` (float): Minimum confidence for pose tracking. Default: 0.5

#### Methods

- `detect_pose(image)`: Detect pose landmarks in an image
- `get_body_angles(pose_result)`: Calculate body angles from pose landmarks
- `draw_pose(image, pose_result)`: Draw pose landmarks on image
- `get_landmark_coordinates(pose_result, landmark_name)`: Get specific landmark coordinates
- `close()`: Clean up resources

### ActivityClassifier

Classifies human activities based on pose landmarks.

#### Methods

- `classify_activity(pose_result, angles)`: Classify activity from pose data
- `get_activity_description(activity)`: Get human-readable activity description

#### Supported Activities

- **sitting**: Person is in a sitting position
- **lying**: Person is lying down
- **standing**: Person is standing upright
- **squatting**: Person is in a squatting position
- **unknown**: Unable to classify the current activity

### PoseUtils

Utility functions for pose processing and analysis.

#### Static Methods

- `calculate_distance_2d(point1, point2)`: Calculate 2D distance between points
- `calculate_distance_3d(point1, point2)`: Calculate 3D distance between points
- `normalize_landmarks(landmarks, width, height)`: Normalize landmarks to image dimensions
- `get_bounding_box(landmarks)`: Get bounding box for pose landmarks
- `smooth_landmarks(current, previous, factor)`: Apply temporal smoothing
- `create_pose_heatmap(landmarks, shape)`: Create pose heatmap visualization

## Examples

The library includes comprehensive examples:

- `examples/basic_usage.py`: Basic pose detection and activity classification
- `examples/advanced_usage.py`: Advanced features including custom activities and batch processing

Run examples:

```bash
python examples/basic_usage.py
python examples/advanced_usage.py
```

## Configuration

### Adjusting Detection Sensitivity

```python
# More sensitive detection
pose_detector = PoseDetector(
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# More strict detection
pose_detector = PoseDetector(
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
```

### Custom Activity Thresholds

```python
from pose_sense import ActivityClassifier

classifier = ActivityClassifier()

# Modify thresholds
classifier.thresholds['sitting']['hip_angle_min'] = 60
classifier.thresholds['sitting']['hip_angle_max'] = 130
```

## Performance Considerations

- For real-time applications, consider using `model_complexity=0` for faster processing
- Enable `smooth_landmarks=True` for video streams to reduce jitter
- Process every nth frame in video for better performance
- Use appropriate image resolution (recommended: 640x480 to 1280x720)

## Troubleshooting

### Common Issues

1. **No pose detected**: Ensure the person is fully visible in the frame
2. **Poor accuracy**: Check lighting conditions and image quality
3. **Slow performance**: Reduce model complexity or image resolution
4. **Installation issues**: Ensure all dependencies are properly installed

### MediaPipe Requirements

MediaPipe requires specific system configurations. If you encounter issues:

```bash
pip install --upgrade mediapipe
pip install --upgrade opencv-python
```

## Contributing

We welcome contributions to improve PoseSense. Please feel free to submit issues, feature requests, or pull requests.

### Development Setup

```bash
git clone https://github.com/proleak-innovation/pose-sense.git
cd pose-sense
pip install -r requirements.txt
pip install -e .
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Citation

If you use PoseSense in your research or projects, please cite:

```
PoseSense: Human Pose Detection and Activity Classification Library
Proleak Innovation
https://github.com/proleak-innovation/pose-sense
```

## Contact

**Proleak Innovation**

- Email: center@proleakinnovation.com
- Website: https://proleakinnovation.com
- GitHub: https://github.com/proleak-innovation

## Acknowledgments

This library is built on top of Google's MediaPipe framework. We thank the MediaPipe team for their excellent work in pose detection technology.

## Version History

### 1.0.0
- Initial release
- Basic pose detection and activity classification
- Support for sitting, lying, standing, and squatting detection
- Real-time video processing capabilities
- Comprehensive examples and documentation