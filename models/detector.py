from ultralytics import YOLO

class ObjectDetector:
    
    def __init__(self, model_path: str, target_labels: list):
        self.model = YOLO(model_path)
        self.target_labels = set(target_labels)
    
    def detect(self, frame):
        """Run detection and return bounding boxes for target labels."""
        results = self.model(frame, stream=True)
        detections = []
        
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.model.names[cls]
                
                if label in self.target_labels:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    detections.append({
                        'label': label,
                        'bbox': (x1, y1, x2, y2),
                        'center': (cx, cy)
                    })
        
        return detections