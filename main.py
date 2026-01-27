"""Main application entry point."""
import cv2
from models.detector import ObjectDetector
from utils import VideoSource, MultiOverlayManager
import config


def main():
    # Get list of target labels
    target_labels = list(config.DETECTION_TARGETS.keys())

    detector = ObjectDetector(config.MODEL_PATH, target_labels)
    
    with VideoSource(config.VIDEO_SOURCE) as video_source, \
         MultiOverlayManager(config.DETECTION_TARGETS) as overlay_manager:
        
        print(f"Detecting: {', '.join(target_labels)}")
        
        # Create named window with specific size
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.WINDOW_NAME, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
        
        while True:
            ret, frame = video_source.read()
            if not ret:
                break
            
            # Optionally resize the frame itself
            if config.RESIZE_FRAME:
                frame = cv2.resize(frame, (config.WINDOW_WIDTH, config.WINDOW_HEIGHT))
            
            # Detect target objects
            detections = detector.detect(frame)
            
            # Apply overlay for each detection
            for detection in detections:
                frame = overlay_manager.apply_overlay_for_detection(frame, detection)
            
            # Display result
            cv2.imshow(config.WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == config.ESC_KEY:
                break
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()