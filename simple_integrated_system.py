#!/usr/bin/env python3
"""
Simple Integrated System - Basic connection to existing systems
==============================================================
This system demonstrates how to connect to your existing specialized systems
without complex integration issues.
"""

import cv2
import numpy as np
import time
import sys
import os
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

# Test imports
OCR_AVAILABLE = False
OBJECT_AVAILABLE = False
TRAFFIC_AVAILABLE = False

# Test OCR System
try:
    from ocr1_llm import TextProcessor, TTSHandler
    OCR_AVAILABLE = True
    print("✓ OCR System available")
except ImportError as e:
    print(f"✗ OCR System not available: {e}")

# Test Object Detection System
try:
    from unified_vision_system import UnifiedVisionSystem
    OBJECT_AVAILABLE = True
    print("✓ Object Detection System available")
except ImportError as e:
    print(f"✗ Object Detection System not available: {e}")

# Test Traffic Light System
try:
    from realtime_traffic_light_system import RealTimeTrafficLightDetector
    TRAFFIC_AVAILABLE = True
    print("✓ Traffic Light System available")
except ImportError as e:
    print(f"✗ Traffic Light System not available: {e}")

# ============================================================================
# Simple Integrated System
# ============================================================================

class SimpleIntegratedSystem:
    """Simple system that connects to existing specialized systems"""
    
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        
        print("\n" + "="*60)
        print("🚀 Initializing Simple Integrated System")
        print("="*60)
        
        # Initialize available systems
        self.systems = {}
        
        if OBJECT_AVAILABLE:
            try:
                self.systems['object'] = UnifiedVisionSystem()
                print("✓ Object Detection System initialized")
            except Exception as e:
                print(f"✗ Object Detection System failed: {e}")
                self.systems['object'] = None
        
        if OCR_AVAILABLE:
            try:
                # Initialize OCR components
                self.systems['ocr_processor'] = TextProcessor("dummy_key")  # Will handle API key later
                self.systems['ocr_tts'] = TTSHandler()
                print("✓ OCR System initialized")
            except Exception as e:
                print(f"✗ OCR System failed: {e}")
                self.systems['ocr_processor'] = None
                self.systems['ocr_tts'] = None
        
        if TRAFFIC_AVAILABLE:
            try:
                self.systems['traffic'] = RealTimeTrafficLightDetector()
                print("✓ Traffic Light System initialized")
            except Exception as e:
                print(f"✗ Traffic Light System failed: {e}")
                self.systems['traffic'] = None
        
        print("✓ System initialization completed")
        print("="*60)
    
    def run(self):
        """Main execution loop"""
        # Initialize camera
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print(f"✗ Cannot open camera {self.camera_id}")
            return
        
        print(f"\n🚀 Starting Simple Integrated System")
        print(f"📹 Camera {self.camera_id} active")
        print(f"🔍 Available systems:")
        print(f"  - Object Detection: {'✓' if self.systems.get('object') else '✗'}")
        print(f"  - OCR System: {'✓' if self.systems.get('ocr_processor') else '✗'}")
        print(f"  - Traffic Light: {'✓' if self.systems.get('traffic') else '✗'}")
        print("Press 'q' to quit")
        print("-" * 60)
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                frame_count += 1
                
                # Process with available systems (every 5th frame for performance)
                if frame_count % 5 == 0:
                    self._process_frame(frame, frame_count)
                
                # Draw status
                self._draw_status(frame, frame_count)
                
                # Display frame
                cv2.imshow("Simple Integrated System", frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\n🛑 Stopping system...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Simple Integrated System stopped")
    
    def _process_frame(self, frame, frame_count):
        """Process frame with available systems"""
        
        # Object Detection
        if self.systems.get('object'):
            try:
                # Use the existing object detection system
                object_result = self.systems['object'].detect_objects(frame)
                if object_result:
                    print(f"🎯 Objects: {object_result}")
            except Exception as e:
                print(f"✗ Object detection error: {e}")
        
        # OCR Detection
        if self.systems.get('object') and self.systems.get('ocr_processor'):
            try:
                # Use the existing OCR system
                ocr_result = self.systems['object'].detect_text(frame)
                if ocr_result:
                    print(f"📝 Text: {ocr_result}")
            except Exception as e:
                print(f"✗ OCR error: {e}")
        
        # Traffic Light Detection
        if self.systems.get('traffic'):
            try:
                # Use the existing traffic light system
                traffic_result = self.systems['traffic'].process_frame(frame)
                if traffic_result and 'detections' in traffic_result:
                    detections = traffic_result['detections']
                    if detections:
                        print(f"🚦 Traffic lights: {len(detections)} detected")
            except Exception as e:
                print(f"✗ Traffic light error: {e}")
    
    def _draw_status(self, frame, frame_count):
        """Draw system status on frame"""
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # System status
        y_offset = 60
        systems = [
            ("Object Detection", self.systems.get('object') is not None),
            ("OCR System", self.systems.get('ocr_processor') is not None),
            ("Traffic Light", self.systems.get('traffic') is not None)
        ]
        
        for system_name, is_active in systems:
            color = (0, 255, 0) if is_active else (0, 0, 255)
            status = "✓" if is_active else "✗"
            cv2.putText(frame, f"{status} {system_name}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_offset += 25
        
        # Main title
        cv2.putText(frame, "SIMPLE INTEGRATED SYSTEM", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main entry point"""
    print("=" * 60)
    print("🌟 Simple Integrated System")
    print("=" * 60)
    print("This system connects to your existing specialized systems:")
    print("  ✓ OCR System (OCR/ocr1_llm.py)")
    print("  ✓ Object Detection (object_detection/unified_vision_system.py)")
    print("  ✓ Traffic Light (traffic_light/realtime_traffic_light_system.py)")
    print("=" * 60)
    
    # Check if any systems are available
    if not any([OBJECT_AVAILABLE, OCR_AVAILABLE, TRAFFIC_AVAILABLE]):
        print("\n❌ No specialized systems available. Please check your imports.")
        return
    
    # Initialize and run system
    try:
        system = SimpleIntegratedSystem(camera_id=0)
        system.run()
    except Exception as e:
        print(f"\n❌ System error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
