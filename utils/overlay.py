import cv2
import numpy as np

class OverlayManager:
    
    def __init__(self, video_path: str, width: int, height: int, alpha: float = 0.7):
        self.video = cv2.VideoCapture(video_path)
        if not self.video.isOpened():
            raise ValueError(f"Cannot open overlay video: {video_path}")
        
        self.width = width
        self.height = height
        self.alpha = alpha
        self.video_path = video_path
    
    def get_frame(self):
        """Get next overlay frame, looping if necessary."""
        ret, frame = self.video.read()
        
        if not ret:
            self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.video.read()
        
        if ret:
            return cv2.resize(frame, (self.width, self.height))
        return None
    
    def apply_overlay(self, base_frame, overlay_frame, center_x, center_y, offset_y=20):
        """Apply overlay to base frame at specified position."""
        # Calculate position (centered horizontally, offset vertically)
        overlay_x = center_x - self.width // 2
        overlay_y = center_y - self.height - offset_y
        
        # Ensure overlay stays within frame bounds
        overlay_x = max(0, min(overlay_x, base_frame.shape[1] - self.width))
        overlay_y = max(0, min(overlay_y, base_frame.shape[0] - self.height))
        
        # Check if overlay fits in frame
        if (overlay_y + self.height > base_frame.shape[0] or 
            overlay_x + self.width > base_frame.shape[1]):
            return base_frame
        
        # Extract region of interest
        roi = base_frame[overlay_y:overlay_y + self.height,
                         overlay_x:overlay_x + self.width]
        
        # Blend overlay with ROI
        blended = cv2.addWeighted(roi, 1 - self.alpha, overlay_frame, self.alpha, 0)
        
        # Place blended region back
        base_frame[overlay_y:overlay_y + self.height,
                   overlay_x:overlay_x + self.width] = blended
        
        return base_frame
    
    def release(self):
        """Release overlay video."""
        self.video.release()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class MultiOverlayManager:
    """Manages multiple overlay managers for different detection targets."""
    
    def __init__(self, targets_config: dict):
        """
        Initialize multiple overlay managers.
        
        Args:
            targets_config: Dict mapping labels to overlay configs
                Example: {
                    "mouse": {"overlay_path": "...", "width": 250, ...},
                    "tv": {"overlay_path": "...", "width": 400, ...}
                }
        """
        self.overlays = {}
        
        for label, config in targets_config.items():
            try:
                self.overlays[label] = OverlayManager(
                    video_path=config["overlay_path"],
                    width=config["width"],
                    height=config["height"],
                    alpha=config["alpha"]
                )
            except Exception as e:
                print(f"Warning: Could not load overlay for '{label}': {e}")
    
    def apply_overlay_for_detection(self, frame, detection):
        """Apply appropriate overlay based on detection label."""
        label = detection['label']
        
        if label not in self.overlays:
            return frame
        
        overlay_manager = self.overlays[label]
        overlay_frame = overlay_manager.get_frame()
        
        if overlay_frame is not None:
            cx, cy = detection['center']
            # Get offset_y from config if available
            offset_y = 20  # default
            frame = overlay_manager.apply_overlay(frame, overlay_frame, cx, cy, offset_y)
        
        return frame
    
    def release_all(self):
        """Release all overlay managers."""
        for overlay in self.overlays.values():
            overlay.release()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release_all()