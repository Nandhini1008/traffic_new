#!/usr/bin/env python3
"""
Integrated Vision System - Connects to Existing Specialized Systems
==================================================================
This system properly connects to your existing:
- OCR System (OCR/ocr1_llm.py)
- Object Detection System (object_detection/unified_vision_system.py) 
- Traffic Light System (traffic_light/realtime_traffic_light_system.py)
"""

import cv2
import numpy as np
import time
import threading
import queue
import sys
import os
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Import Existing Systems
# ============================================================================

# Add project paths to sys.path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'OCR'))
sys.path.append(os.path.join(current_dir, 'object_detection'))
sys.path.append(os.path.join(current_dir, 'traffic_light'))

print("🔗 Connecting to existing specialized systems...")

# Import OCR System
try:
    from ocr1_llm import TextProcessor, TTSHandler, RealTimeTextProcessor
    OCR_SYSTEM_AVAILABLE = True
    print("✓ OCR System connected successfully")
except ImportError as e:
    OCR_SYSTEM_AVAILABLE = False
    print(f"✗ OCR System connection failed: {e}")

# Import Object Detection System (using detect.py)
try:
    from detect import generate_scene_description, model, classes
    OBJECT_SYSTEM_AVAILABLE = True
    print("✓ Object Detection System (detect.py) connected successfully")
except ImportError as e:
    OBJECT_SYSTEM_AVAILABLE = False
    print(f"✗ Object Detection System connection failed: {e}")

# Import OCR System from unified vision system
try:
    from unified_vision_system import UnifiedVisionSystem
    OCR_SYSTEM_AVAILABLE = True
    print("✓ OCR System (unified_vision_system) connected successfully")
except ImportError as e:
    OCR_SYSTEM_AVAILABLE = False
    print(f"✗ OCR System connection failed: {e}")

# Import Traffic Light System
try:
    from realtime_traffic_light_system import RealTimeTrafficLightDetector
    TRAFFIC_SYSTEM_AVAILABLE = True
    print("✓ Traffic Light System connected successfully")
except ImportError as e:
    TRAFFIC_SYSTEM_AVAILABLE = False
    print(f"✗ Traffic Light System connection failed: {e}")

# ============================================================================
# Configuration
# ============================================================================

# API Configuration
TOGETHER_API_KEY = "a60c2c24e4f37100bf8dea9930a9a8a0d354b122c597847eca8dad4ee1551efd"

# System Configuration
CAMERA_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30

# ============================================================================
# Integrated Vision System
# ============================================================================

class IntegratedVisionSystem:
    """Main system that connects to existing specialized systems"""
    
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        
        # Speech stability tracking
        self.last_spoken_result = ""
        self.speech_stable_count = 0
        self.SPEECH_STABILITY_THRESHOLD = 3  # Frames before speaking
        
        print("\n" + "="*60)
        print("🚀 Initializing Integrated Vision System")
        print("="*60)
        
        # Initialize existing systems
        self._initialize_systems()
        
        # Initialize camera
        self._initialize_camera()
        
        print("✓ All systems initialized and connected")
        print("="*60)
    
    def _initialize_systems(self):
        """Initialize all available specialized systems"""
        
        # Initialize Object Detection System (using detect.py)
        if OBJECT_SYSTEM_AVAILABLE:
            try:
                self.object_model = model
                self.object_classes = classes
                print("✓ Object Detection System (detect.py) initialized")
            except Exception as e:
                print(f"✗ Object Detection System initialization failed: {e}")
                self.object_model = None
                self.object_classes = None
        else:
            self.object_model = None
            self.object_classes = None
        
        # Initialize OCR System
        if OCR_SYSTEM_AVAILABLE:
            try:
                self.ocr_processor = TextProcessor(TOGETHER_API_KEY)
                self.ocr_tts = TTSHandler()
                self.ocr_system = UnifiedVisionSystem()  # For OCR detection
                print("✓ OCR System initialized")
            except Exception as e:
                print(f"✗ OCR System initialization failed: {e}")
                self.ocr_processor = None
                self.ocr_tts = None
                self.ocr_system = None
        else:
            self.ocr_processor = None
            self.ocr_tts = None
            self.ocr_system = None
        
        # Initialize Traffic Light System
        if TRAFFIC_SYSTEM_AVAILABLE:
            try:
                self.traffic_system = RealTimeTrafficLightDetector()
                print("✓ Traffic Light System initialized")
            except Exception as e:
                print(f"✗ Traffic Light System initialization failed: {e}")
                self.traffic_system = None
        else:
            self.traffic_system = None
    
    def _initialize_camera(self):
        """Initialize camera for all systems"""
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        
        if not self.cap.isOpened():
            raise Exception(f"Cannot open camera {self.camera_id}")
        
        print(f"✓ Camera {self.camera_id} initialized")
    
    def run(self):
        """Main execution loop with integrated systems"""
        print(f"\n🚀 Starting Integrated Vision System")
        print(f"📹 Camera {self.camera_id} active")
        print(f"🔍 Connected systems:")
        print(f"  - Object Detection: {'✓' if self.object_model else '✗'}")
        print(f"  - OCR System: {'✓' if self.ocr_system else '✗'}")
        print(f"  - Traffic Light: {'✓' if self.traffic_system else '✗'}")
        print("Press 'q' to quit")
        print("-" * 60)
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                frame_count += 1
                
                # Process with all available systems
                self._process_frame(frame, frame_count)
                
                # Display frame
                cv2.imshow("Integrated Vision System", frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\n🛑 Stopping system...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("✅ Integrated Vision System stopped")
    
    def _process_frame(self, frame, frame_count):
        """Process frame with all available systems and combine results for speech"""
        
        # Process every 5th frame for performance
        if frame_count % 5 != 0:
            return
        
        # Collect results from all systems
        all_results = []
        
        # Object Detection using detect.py
        if self.object_model:
            try:
                # Run YOLOv8 inference
                results = self.object_model.predict(
                    source=frame,
                    stream=False,
                    conf=0.5,
                    imgsz=640,
                    verbose=False,
                    save=False
                )
                
                # Process detections
                detections = []
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls = int(box.cls[0])
                            confidence = float(box.conf[0])
                            
                            if confidence > 0.5:
                                x1, y1, x2, y2 = box.xyxy[0]
                                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                                
                                label = self.object_classes[cls]
                                
                                detections.append({
                                    'label': label,
                                    'confidence': confidence,
                                    'box': [x1, y1, x2, y2]
                                })
                
                # Generate scene description using detect.py function
                if detections:
                    object_description = generate_scene_description(detections)
                    if object_description and object_description != "no objects detected":
                        all_results.append(f"Objects: {object_description}")
                        print(f"🎯 Objects: {object_description}")
                        
            except Exception as e:
                print(f"✗ Object detection error: {e}")
        
        # OCR Detection
        if self.ocr_system and self.ocr_processor and self.ocr_tts:
            try:
                # Use OCR system to detect text
                ocr_texts = self.ocr_system.detect_text(frame)
                if ocr_texts:
                    # Process with LLM for better description
                    processed_text = self.ocr_processor.combine_texts(ocr_texts)
                    if processed_text:
                        all_results.append(f"Text: {processed_text}")
                        print(f"📝 Text: {processed_text}")
            except Exception as e:
                print(f"✗ OCR processing error: {e}")
        
        # Traffic Light Detection
        if self.traffic_system:
            try:
                # Use the existing traffic light system
                traffic_result = self.traffic_system.process_frame(frame)
                if traffic_result and 'detections' in traffic_result:
                    detections = traffic_result['detections']
                    if detections:
                        traffic_description = f"Traffic light detected"
                        all_results.append(traffic_description)
                        print(f"🚦 {traffic_description}")
            except Exception as e:
                print(f"✗ Traffic light detection error: {e}")
        
        # Combine all results and speak with stability checking
        if all_results:
            combined_result = ". ".join(all_results)
            print(f"\n🔊 COMBINED RESULT: {combined_result}")
            
            # Check if result is stable before speaking
            if combined_result != self.last_spoken_result:
                self.speech_stable_count = 0
            else:
                self.speech_stable_count += 1
            
            # Speak only if result is stable and different from last spoken
            if (self.speech_stable_count >= self.SPEECH_STABILITY_THRESHOLD and 
                combined_result != self.last_spoken_result):
                
                if self.ocr_tts:
                    try:
                        print(f"🎤 SPEAKING: {combined_result}")
                        self.ocr_tts.speak_immediately(combined_result)
                        self.last_spoken_result = combined_result
                    except Exception as e:
                        print(f"✗ TTS error: {e}")
        
        # Draw system status
        self._draw_status(frame, frame_count)
    
    def _draw_status(self, frame, frame_count):
        """Draw system status on frame"""
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # System status
        y_offset = 60
        systems = [
            ("Object Detection", self.object_model is not None),
            ("OCR System", self.ocr_system is not None),
            ("Traffic Light", self.traffic_system is not None)
        ]
        
        for system_name, is_active in systems:
            color = (0, 255, 0) if is_active else (0, 0, 255)
            status = "✓" if is_active else "✗"
            cv2.putText(frame, f"{status} {system_name}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_offset += 25
        
        # Main title
        cv2.putText(frame, "INTEGRATED VISION SYSTEM", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main entry point"""
    print("=" * 60)
    print("🌟 Integrated Vision System")
    print("=" * 60)
    print("This system connects to your existing specialized systems:")
    print("  ✓ OCR System (OCR/ocr1_llm.py)")
    print("  ✓ Object Detection (object_detection/unified_vision_system.py)")
    print("  ✓ Traffic Light (traffic_light/realtime_traffic_light_system.py)")
    print("=" * 60)
    
    # Check if any systems are available
    if not any([OBJECT_SYSTEM_AVAILABLE, OCR_SYSTEM_AVAILABLE, TRAFFIC_SYSTEM_AVAILABLE]):
        print("\n❌ No specialized systems available. Please check your imports.")
        return
    
    # Initialize and run system
    try:
        system = IntegratedVisionSystem(camera_id=CAMERA_ID)
        system.run()
    except Exception as e:
        print(f"\n❌ System error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
