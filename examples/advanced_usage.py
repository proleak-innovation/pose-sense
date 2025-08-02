"""
Advanced usage example for PoseSense library.

This example demonstrates advanced features including custom activity detection,
landmark smoothing, and batch processing.
"""

import cv2
import numpy as np
import os
from typing import List, Dict, Any
from pose_sense import PoseDetector, ActivityClassifier, PoseUtils


class CustomActivityClassifier(ActivityClassifier):
    """Extended activity classifier with custom activities."""
    
    def __init__(self):
        super().__init__()
        # Add custom activity thresholds
        self.thresholds['exercising'] = {
            'movement_threshold': 0.1,
            'arm_activity_min': 30
        }
        self.thresholds['reading'] = {
            'head_angle_max': 30,
            'trunk_angle_max': 20,
            'stable_position': True
        }
    
    def classify_activity(self, pose_result: Dict[str, Any], 
                         angles: Dict[str, float],
                         previous_poses: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Extended classification with custom activities."""
        
        # Get base classification
        base_result = super().classify_activity(pose_result, angles)
        
        # Add custom activity checks
        if previous_poses:
            exercise_score = self._classify_exercising(pose_result, previous_poses)
            base_result['all_scores']['exercising'] = exercise_score
            
            reading_score = self._classify_reading(pose_result, angles, previous_poses)
            base_result['all_scores']['reading'] = reading_score
            
            # Recalculate best activity including custom ones
            best_activity = max(base_result['all_scores'].keys(), 
                              key=lambda k: base_result['all_scores'][k])
            best_confidence = base_result['all_scores'][best_activity]
            
            if best_confidence >= self.min_confidence:
                base_result['activity'] = best_activity
                base_result['confidence'] = best_confidence
        
        return base_result
    
    def _classify_exercising(self, current_pose: Dict[str, Any], 
                           previous_poses: List[Dict[str, Any]]) -> float:
        """Detect exercising based on movement patterns."""
        if len(previous_poses) < 5:
            return 0.0
        
        # Calculate movement between frames
        movement_scores = []
        
        for i in range(1, min(6, len(previous_poses) + 1)):
            prev_landmarks = previous_poses[-i]['landmarks']
            curr_landmarks = current_pose['landmarks']
            
            total_movement = 0.0
            valid_landmarks = 0
            
            # Check key movement landmarks
            key_landmarks = [11, 12, 13, 14, 15, 16]  # Shoulders, elbows, wrists
            
            for idx in key_landmarks:
                if (idx < len(prev_landmarks) and idx < len(curr_landmarks) and
                    prev_landmarks[idx]['visibility'] > 0.5 and 
                    curr_landmarks[idx]['visibility'] > 0.5):
                    
                    movement = PoseUtils.calculate_distance_2d(
                        (prev_landmarks[idx]['x'], prev_landmarks[idx]['y']),
                        (curr_landmarks[idx]['x'], curr_landmarks[idx]['y'])
                    )
                    total_movement += movement
                    valid_landmarks += 1
            
            if valid_landmarks > 0:
                avg_movement = total_movement / valid_landmarks
                movement_scores.append(avg_movement)
        
        if movement_scores:
            avg_movement = sum(movement_scores) / len(movement_scores)
            return min(1.0, avg_movement / self.thresholds['exercising']['movement_threshold'])
        
        return 0.0
    
    def _classify_reading(self, pose_result: Dict[str, Any], 
                         angles: Dict[str, float],
                         previous_poses: List[Dict[str, Any]]) -> float:
        """Detect reading posture."""
        score = 0.0
        criteria_met = 0
        total_criteria = 0
        
        # Check head position (looking down slightly)
        if 'trunk_angle' in angles:
            if angles['trunk_angle'] <= self.thresholds['reading']['trunk_angle_max']:
                criteria_met += 1
            total_criteria += 1
        
        # Check stability (low movement over time)
        if len(previous_poses) >= 3:
            stability_score = self._check_position_stability(pose_result, previous_poses[-3:])
            if stability_score > 0.7:
                criteria_met += 1
            total_criteria += 1
        
        if total_criteria > 0:
            score = criteria_met / total_criteria
        
        return score
    
    def _check_position_stability(self, current_pose: Dict[str, Any], 
                                previous_poses: List[Dict[str, Any]]) -> float:
        """Check if pose is stable over time."""
        if not previous_poses:
            return 0.0
        
        # Check stability of key landmarks
        key_landmarks = [0, 11, 12]  # Nose, shoulders
        stability_scores = []
        
        for landmark_idx in key_landmarks:
            movements = []
            
            for prev_pose in previous_poses:
                if (landmark_idx < len(current_pose['landmarks']) and 
                    landmark_idx < len(prev_pose['landmarks'])):
                    
                    curr_lm = current_pose['landmarks'][landmark_idx]
                    prev_lm = prev_pose['landmarks'][landmark_idx]
                    
                    if curr_lm['visibility'] > 0.5 and prev_lm['visibility'] > 0.5:
                        movement = PoseUtils.calculate_distance_2d(
                            (curr_lm['x'], curr_lm['y']),
                            (prev_lm['x'], prev_lm['y'])
                        )
                        movements.append(movement)
            
            if movements:
                avg_movement = sum(movements) / len(movements)
                stability_score = max(0.0, 1.0 - (avg_movement * 10))  # Scale factor
                stability_scores.append(stability_score)
        
        return sum(stability_scores) / len(stability_scores) if stability_scores else 0.0


def batch_process_images(image_directory: str, output_directory: str = None):
    """Process multiple images in batch."""
    
    pose_detector = PoseDetector()
    activity_classifier = CustomActivityClassifier()
    
    # Create output directory if specified
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for filename in os.listdir(image_directory):
        if any(filename.lower().endswith(ext) for ext in image_extensions):
            image_files.append(filename)
    
    print(f"Found {len(image_files)} images to process.")
    
    results = []
    
    for i, filename in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {filename}")
        
        image_path = os.path.join(image_directory, filename)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Could not load image: {filename}")
            continue
        
        # Detect pose
        pose_result = pose_detector.detect_pose(image)
        
        if pose_result:
            # Get body angles
            angles = pose_detector.get_body_angles(pose_result)
            
            # Classify activity
            classification = activity_classifier.classify_activity(pose_result, angles)
            
            # Store results
            result = {
                'filename': filename,
                'activity': classification['activity'],
                'confidence': classification['confidence'],
                'angles': angles,
                'all_scores': classification['all_scores']
            }
            results.append(result)
            
            # Save annotated image if output directory specified
            if output_directory:
                annotated_image = pose_detector.draw_pose(image, pose_result)
                
                # Add text annotations
                cv2.putText(annotated_image, 
                           f"Activity: {classification['activity']}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_image, 
                           f"Confidence: {classification['confidence']:.2f}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                output_path = os.path.join(output_directory, f"annotated_{filename}")
                cv2.imwrite(output_path, annotated_image)
        else:
            result = {
                'filename': filename,
                'activity': 'no_pose_detected',
                'confidence': 0.0,
                'angles': {},
                'all_scores': {}
            }
            results.append(result)
    
    pose_detector.close()
    
    # Print summary
    activity_counts = {}
    for result in results:
        activity = result['activity']
        activity_counts[activity] = activity_counts.get(activity, 0) + 1
    
    print(f"\nBatch processing complete. Processed {len(results)} images.")
    print("Activity summary:")
    for activity, count in activity_counts.items():
        percentage = (count / len(results)) * 100
        print(f"  {activity}: {count} images ({percentage:.1f}%)")
    
    return results


def real_time_analysis_with_history():
    """Real-time analysis with pose history for better classification."""
    
    pose_detector = PoseDetector(
        smooth_landmarks=True,
        min_tracking_confidence=0.7
    )
    activity_classifier = CustomActivityClassifier()
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    pose_history = []
    max_history_length = 10
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect pose
            pose_result = pose_detector.detect_pose(frame)
            
            if pose_result:
                # Add to history
                pose_history.append(pose_result)
                if len(pose_history) > max_history_length:
                    pose_history.pop(0)
                
                # Get body angles
                angles = pose_detector.get_body_angles(pose_result)
                
                # Classify activity with history
                classification = activity_classifier.classify_activity(
                    pose_result, angles, pose_history[:-1]
                )
                
                # Draw pose
                annotated_frame = pose_detector.draw_pose(frame, pose_result)
                
                # Create info panel
                info_panel = np.zeros((200, frame.shape[1], 3), dtype=np.uint8)
                
                # Add classification info
                cv2.putText(info_panel, f"Activity: {classification['activity']}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(info_panel, f"Confidence: {classification['confidence']:.2f}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Show all activity scores
                y_offset = 90
                for activity, score in classification['all_scores'].items():
                    color = (0, 255, 0) if activity == classification['activity'] else (255, 255, 255)
                    cv2.putText(info_panel, f"{activity}: {score:.2f}", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                    y_offset += 25
                
                # Combine frame and info panel
                combined_frame = np.vstack([annotated_frame, info_panel])
                cv2.imshow('Advanced Pose Analysis', combined_frame)
            else:
                cv2.putText(frame, "No pose detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Advanced Pose Analysis', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()


def main():
    """Main function demonstrating advanced features."""
    
    print("PoseSense Advanced Usage Example")
    print("================================")
    print("1. Real-time analysis with history")
    print("2. Batch process images")
    print("3. Custom activity detection")
    
    choice = input("Select option (1-3): ").strip()
    
    if choice == "1":
        print("Starting real-time analysis with pose history...")
        real_time_analysis_with_history()
    elif choice == "2":
        image_dir = input("Enter path to image directory: ").strip()
        output_dir = input("Enter output directory (optional): ").strip()
        
        if os.path.exists(image_dir):
            output_dir = output_dir if output_dir else None
            batch_process_images(image_dir, output_dir)
        else:
            print(f"Directory not found: {image_dir}")
    elif choice == "3":
        print("Starting custom activity detection...")
        real_time_analysis_with_history()
    else:
        print("Invalid choice. Starting real-time analysis...")
        real_time_analysis_with_history()


if __name__ == "__main__":
    main()