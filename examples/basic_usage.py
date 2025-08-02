"""
Basic usage example for PoseSense library.

This example demonstrates how to use the PoseSense library to detect poses
and classify activities from images or video streams.
"""

import cv2
import numpy as np
from pose_sense import PoseDetector, ActivityClassifier


def main():
    """Main function demonstrating basic usage."""
    
    # Initialize the pose detector and activity classifier
    pose_detector = PoseDetector(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    activity_classifier = ActivityClassifier()
    
    # Option 1: Process a single image
    print("Processing single image...")
    image_path = "sample_image.jpg"  # Replace with your image path
    
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            print("Using webcam instead...")
            process_webcam(pose_detector, activity_classifier)
            return
        
        # Detect pose
        pose_result = pose_detector.detect_pose(image)
        
        if pose_result:
            # Get body angles
            angles = pose_detector.get_body_angles(pose_result)
            
            # Classify activity
            classification = activity_classifier.classify_activity(pose_result, angles)
            
            # Draw pose on image
            annotated_image = pose_detector.draw_pose(image, pose_result)
            
            # Add classification text
            cv2.putText(annotated_image, 
                       f"Activity: {classification['activity']}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_image, 
                       f"Confidence: {classification['confidence']:.2f}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display result
            cv2.imshow('Pose Detection Result', annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # Print detailed results
            print(f"Detected Activity: {classification['activity']}")
            print(f"Confidence: {classification['confidence']:.2f}")
            print(f"Details: {classification['details']}")
            print(f"All Scores: {classification['all_scores']}")
            print(f"Body Angles: {angles}")
        else:
            print("No pose detected in the image.")
            
    except Exception as e:
        print(f"Error processing image: {e}")
        print("Trying webcam instead...")
        process_webcam(pose_detector, activity_classifier)


def process_webcam(pose_detector, activity_classifier):
    """Process video stream from webcam."""
    
    # Option 2: Process webcam video
    print("Starting webcam processing. Press 'q' to quit.")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break
            
            # Detect pose
            pose_result = pose_detector.detect_pose(frame)
            
            if pose_result:
                # Get body angles
                angles = pose_detector.get_body_angles(pose_result)
                
                # Classify activity
                classification = activity_classifier.classify_activity(pose_result, angles)
                
                # Draw pose on frame
                annotated_frame = pose_detector.draw_pose(frame, pose_result)
                
                # Add classification text
                cv2.putText(annotated_frame, 
                           f"Activity: {classification['activity']}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, 
                           f"Confidence: {classification['confidence']:.2f}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show angles (optional)
                y_offset = 90
                for angle_name, angle_value in angles.items():
                    cv2.putText(annotated_frame, 
                               f"{angle_name}: {angle_value:.1f}°", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    y_offset += 25
                
                # Display frame
                cv2.imshow('Live Pose Detection', annotated_frame)
            else:
                # No pose detected
                cv2.putText(frame, "No pose detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Live Pose Detection', frame)
            
            # Break on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()


def process_video_file(video_path: str):
    """Process a video file."""
    
    pose_detector = PoseDetector()
    activity_classifier = ActivityClassifier()
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    frame_count = 0
    activity_counts = {}
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 5th frame for efficiency
            if frame_count % 5 != 0:
                continue
            
            # Detect pose
            pose_result = pose_detector.detect_pose(frame)
            
            if pose_result:
                # Get body angles
                angles = pose_detector.get_body_angles(pose_result)
                
                # Classify activity
                classification = activity_classifier.classify_activity(pose_result, angles)
                
                # Count activities
                activity = classification['activity']
                if activity in activity_counts:
                    activity_counts[activity] += 1
                else:
                    activity_counts[activity] = 1
                
                print(f"Frame {frame_count}: {activity} (confidence: {classification['confidence']:.2f})")
    
    finally:
        cap.release()
        pose_detector.close()
    
    # Print summary
    print(f"\nVideo processing complete. Processed {frame_count} frames.")
    print("Activity summary:")
    for activity, count in activity_counts.items():
        percentage = (count / sum(activity_counts.values())) * 100
        print(f"  {activity}: {count} frames ({percentage:.1f}%)")


if __name__ == "__main__":
    main()