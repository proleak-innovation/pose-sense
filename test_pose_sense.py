#!/usr/bin/env python3
"""
Simple test script for PoseSense library.

This script tests the basic functionality of the PoseSense library
to ensure all components work correctly.
"""

import sys
import numpy as np
import cv2
from pose_sense import PoseDetector, ActivityClassifier, PoseUtils


def test_pose_detector():
    """Test PoseDetector functionality."""
    print("Testing PoseDetector...")
    
    # Create a simple test image (person-like shape)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    try:
        # Initialize detector
        detector = PoseDetector()
        
        # Test detection (will return None for black image, but shouldn't crash)
        result = detector.detect_pose(test_image)
        
        print("  ✓ PoseDetector initialization successful")
        print(f"  ✓ detect_pose returned: {type(result)}")
        
        # Test other methods with None result
        if result:
            angles = detector.get_body_angles(result)
            print(f"  ✓ get_body_angles returned: {type(angles)}")
            
            annotated = detector.draw_pose(test_image, result)
            print(f"  ✓ draw_pose returned image shape: {annotated.shape}")
        else:
            print("  ✓ No pose detected in test image (expected)")
        
        detector.close()
        print("  ✓ PoseDetector test completed successfully")
        return True
        
    except Exception as e:
        print(f"  ✗ PoseDetector test failed: {e}")
        return False


def test_activity_classifier():
    """Test ActivityClassifier functionality."""
    print("Testing ActivityClassifier...")
    
    try:
        classifier = ActivityClassifier()
        
        # Create mock pose result
        mock_landmarks = []
        for i in range(33):  # MediaPipe has 33 pose landmarks
            mock_landmarks.append({
                'x': 0.5,
                'y': 0.5,
                'z': 0.0,
                'visibility': 0.8
            })
        
        mock_pose_result = {
            'landmarks': mock_landmarks,
            'landmark_names': [
                'NOSE', 'LEFT_EYE_INNER', 'LEFT_EYE', 'LEFT_EYE_OUTER', 'RIGHT_EYE_INNER',
                'RIGHT_EYE', 'RIGHT_EYE_OUTER', 'LEFT_EAR', 'RIGHT_EAR', 'MOUTH_LEFT',
                'MOUTH_RIGHT', 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_ELBOW', 'RIGHT_ELBOW',
                'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_PINKY', 'RIGHT_PINKY', 'LEFT_INDEX',
                'RIGHT_INDEX', 'LEFT_THUMB', 'RIGHT_THUMB', 'LEFT_HIP', 'RIGHT_HIP',
                'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE', 'LEFT_HEEL',
                'RIGHT_HEEL', 'LEFT_FOOT_INDEX', 'RIGHT_FOOT_INDEX'
            ]
        }
        
        mock_angles = {
            'trunk_angle': 10.0,
            'left_leg_angle': 170.0,
            'right_leg_angle': 170.0,
            'left_hip_angle': 170.0,
            'right_hip_angle': 170.0
        }
        
        # Test classification
        result = classifier.classify_activity(mock_pose_result, mock_angles)
        
        print(f"  ✓ classify_activity returned: {type(result)}")
        print(f"  ✓ Activity: {result.get('activity', 'none')}")
        print(f"  ✓ Confidence: {result.get('confidence', 0.0)}")
        
        # Test description
        description = classifier.get_activity_description('standing')
        print(f"  ✓ get_activity_description returned: {description}")
        
        print("  ✓ ActivityClassifier test completed successfully")
        return True
        
    except Exception as e:
        print(f"  ✗ ActivityClassifier test failed: {e}")
        return False


def test_pose_utils():
    """Test PoseUtils functionality."""
    print("Testing PoseUtils...")
    
    try:
        # Test distance calculations
        point1 = (0.0, 0.0)
        point2 = (3.0, 4.0)
        
        distance_2d = PoseUtils.calculate_distance_2d(point1, point2)
        print(f"  ✓ 2D distance calculation: {distance_2d}")
        
        point1_3d = (0.0, 0.0, 0.0)
        point2_3d = (3.0, 4.0, 0.0)
        
        distance_3d = PoseUtils.calculate_distance_3d(point1_3d, point2_3d)
        print(f"  ✓ 3D distance calculation: {distance_3d}")
        
        # Test angle calculation
        vector1 = (1.0, 0.0)
        vector2 = (0.0, 1.0)
        
        angle = PoseUtils.calculate_angle_between_vectors(vector1, vector2)
        print(f"  ✓ Angle calculation: {angle}°")
        
        # Test bounding box
        mock_landmarks = [
            {'x': 0.2, 'y': 0.3, 'z': 0.0, 'visibility': 0.9},
            {'x': 0.8, 'y': 0.7, 'z': 0.0, 'visibility': 0.9}
        ]
        
        bbox = PoseUtils.get_bounding_box(mock_landmarks)
        print(f"  ✓ Bounding box: {bbox}")
        
        print("  ✓ PoseUtils test completed successfully")
        return True
        
    except Exception as e:
        print(f"  ✗ PoseUtils test failed: {e}")
        return False


def test_imports():
    """Test that all imports work correctly."""
    print("Testing imports...")
    
    try:
        # Test individual imports
        from pose_sense.detector import PoseDetector
        from pose_sense.classifier import ActivityClassifier
        from pose_sense.utils import PoseUtils
        
        print("  ✓ Individual module imports successful")
        
        # Test package-level imports
        from pose_sense import PoseDetector as PD
        from pose_sense import ActivityClassifier as AC
        from pose_sense import PoseUtils as PU
        
        print("  ✓ Package-level imports successful")
        
        # Test version and metadata
        import pose_sense
        print(f"  ✓ Library version: {getattr(pose_sense, '__version__', 'unknown')}")
        print(f"  ✓ Library author: {getattr(pose_sense, '__author__', 'unknown')}")
        
        print("  ✓ Import test completed successfully")
        return True
        
    except Exception as e:
        print(f"  ✗ Import test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("PoseSense Library Test Suite")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_pose_utils,
        test_pose_detector,
        test_activity_classifier
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            print()
        except Exception as e:
            print(f"Test failed with exception: {e}")
            print()
    
    print("=" * 40)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed successfully!")
        return 0
    else:
        print("✗ Some tests failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())