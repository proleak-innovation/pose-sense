#!/usr/bin/env python3
"""
PoseSense Demo Script

A simple demonstration of the PoseSense library capabilities.
This script can be used to quickly test pose detection and activity classification.
"""

import cv2
import numpy as np
from pose_sense import PoseDetector, ActivityClassifier


def create_sample_image():
    """Create a sample image for demonstration when no webcam is available."""
    # Create a simple figure for testing
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw a simple stick figure
    cv2.putText(img, "Sample Image - No pose will be detected", 
                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "Use webcam or real image for actual detection", 
                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    return img


def demo_image_processing():
    """Demonstrate pose detection on a single image."""
    print("PoseSense Demo - Image Processing")
    print("================================")
    
    # Initialize components
    pose_detector = PoseDetector()
    activity_classifier = ActivityClassifier()
    
    # Create sample image
    image = create_sample_image()
    
    print("Processing sample image...")
    
    # Detect pose
    pose_result = pose_detector.detect_pose(image)
    
    if pose_result:
        print("✓ Pose detected!")
        
        # Get angles
        angles = pose_detector.get_body_angles(pose_result)
        print(f"Body angles: {angles}")
        
        # Classify activity
        classification = activity_classifier.classify_activity(pose_result, angles)
        print(f"Activity: {classification['activity']}")
        print(f"Confidence: {classification['confidence']:.2f}")
        
        # Draw pose
        annotated_image = pose_detector.draw_pose(image, pose_result)
        
        # Show result
        cv2.imshow('PoseSense Demo', annotated_image)
        print("Press any key to continue...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    else:
        print("No pose detected (expected for sample image)")
        cv2.imshow('PoseSense Demo', image)
        print("Press any key to continue...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    pose_detector.close()


def demo_webcam():
    """Demonstrate real-time pose detection with webcam."""
    print("PoseSense Demo - Webcam Processing")
    print("=================================")
    print("Press 'q' to quit")
    
    # Initialize components
    pose_detector = PoseDetector()
    activity_classifier = ActivityClassifier()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        print("Make sure a webcam is connected and not being used by another application")
        return
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Detect pose
            pose_result = pose_detector.detect_pose(frame)
            
            if pose_result:
                # Get angles
                angles = pose_detector.get_body_angles(pose_result)
                
                # Classify activity
                classification = activity_classifier.classify_activity(pose_result, angles)
                
                # Draw pose
                annotated_frame = pose_detector.draw_pose(frame, pose_result)
                
                # Add text
                cv2.putText(annotated_frame, f"Activity: {classification['activity']}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Confidence: {classification['confidence']:.2f}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow('PoseSense Demo - Webcam', annotated_frame)
            else:
                # No pose detected
                cv2.putText(frame, "No pose detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('PoseSense Demo - Webcam', frame)
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Demo interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()


def main():
    """Main demo function."""
    print("PoseSense Library Demo")
    print("=====================")
    print()
    print("This demo showcases the capabilities of the PoseSense library")
    print("for human pose detection and activity classification.")
    print()
    print("Choose demo mode:")
    print("1. Image processing demo")
    print("2. Webcam real-time demo")
    print("3. Run tests")
    print()
    
    choice = input("Enter your choice (1-3): ").strip()
    
    if choice == "1":
        demo_image_processing()
    elif choice == "2":
        demo_webcam()
    elif choice == "3":
        # Run the test script
        import subprocess
        import sys
        try:
            result = subprocess.run([sys.executable, "test_pose_sense.py"], 
                                  capture_output=False, text=True)
            print(f"Test completed with exit code: {result.returncode}")
        except Exception as e:
            print(f"Error running tests: {e}")
    else:
        print("Invalid choice. Running image demo...")
        demo_image_processing()


if __name__ == "__main__":
    main()