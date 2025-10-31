#!/usr/bin/env python3
"""
Live Vision Pipeline - Real-Time Multi-Modal Detection with Immediate Speech Feedback
====================================================================================
Imports and uses existing functions from detect.py, ocr_order.py, ocr1_llm.py, and realtime_traffic_light_system.py
"""

import cv2
import numpy as np
import time
import threading
import queue
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Import from existing files
# ============================================================================

# Import from detect.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from detect import (
        generate_scene_description,
        calculate_distance,
        is_inside_or_near,
        HELD_ITEMS,
        SITTING_OBJECTS,
        VEHICLES,
        ANIMALS
    )
    DETECT_FUNCTIONS_AVAILABLE = True
    print("✓ detect.py functions imported successfully")
except ImportError as e:
    DETECT_FUNCTIONS_AVAILABLE = False
    print(f"✗ detect.py import failed: {e}")

# Import from OCR directory
try:
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'OCR'))
    from ocr_order import (
        TextProcessor,
        TTSHandler,
        RealTimeOCRPipeline,
        TOGETHER_API_KEY,
        LLM_MODEL,
        TTS_RATE,
        TTS_VOLUME
    )
    OCR_FUNCTIONS_AVAILABLE = True
    print("✓ ocr_order.py functions imported successfully")
except ImportError as e:
    OCR_FUNCTIONS_AVAILABLE = False
    print(f"✗ ocr_order.py import failed: {e}")

# Import from OCR directory
try:
    from ocr1_llm import (
        TextProcessor as OCR1TextProcessor,
        TTSHandler as OCR1TTSHandler
    )
    OCR1_FUNCTIONS_AVAILABLE = True
    print("✓ ocr1_llm.py functions imported successfully")
except ImportError as e:
    OCR1_FUNCTIONS_AVAILABLE = False
    print(f"✗ ocr1_llm.py import failed: {e}")

# Import from Traffic-Light-Detection-YOLOv8 directory
try:
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'traffic_light'))
    from realtime_traffic_light_system import (
        RealTimeTrafficLightDetector,
        WindowsSpeechEngine
    )
    TRAFFIC_FUNCTIONS_AVAILABLE = True
    print("✓ realtime_traffic_light_system.py functions imported successfully")
except ImportError as e:
    TRAFFIC_FUNCTIONS_AVAILABLE = False
    print(f"✗ realtime_traffic_light_system.py import failed: {e}")

# ============================================================================
# Live Vision Pipeline
# ============================================================================

class LiveVisionPipeline:
    """Real-time pipeline that processes all detection systems independently with immediate speech feedback"""
    
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        
        print("\n" + "="*60)
        print("🚀 Initializing Live Vision Pipeline")
        print("="*60)
        
        # Initialize detection systems
        self._initialize_detection_systems()
        
        # Initialize processing systems
        self._initialize_processing_systems()
        
        # Speech queue for immediate feedback
        self.speech_queue = queue.Queue()
        self.speech_thread = None
        self.is_speaking = False
        
        # State tracking
        self.last_object_scene = ""
        self.last_ocr_texts = []
        self.last_traffic_status = ""
        
        print("✓ Live Vision Pipeline initialized")
        print("="*60)
    
    def _initialize_detection_systems(self):
        """Initialize all detection systems"""
        # Object Detection (from detect.py)
        if DETECT_FUNCTIONS_AVAILABLE:
            try:
                from ultralytics import YOLO
                self.object_model = YOLO("yolov8n.pt")
                self.object_classes = self.object_model.names
                print("✓ Object detection system initialized")
            except Exception as e:
                print(f"✗ Object detection failed: {e}")
                self.object_model = None
        else:
            self.object_model = None
        
        # OCR System (from ocr_order.py)
        if OCR_FUNCTIONS_AVAILABLE:
            try:
                from paddleocr import PaddleOCR
                self.ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang='en',
                    rec_batch_num=1
                )
                print("✓ OCR system initialized")
            except Exception as e:
                print(f"✗ OCR system failed: {e}")
                self.ocr = None
        else:
            self.ocr = None
        
        # Traffic Light System (from realtime_traffic_light_system.py)
        if TRAFFIC_FUNCTIONS_AVAILABLE:
            try:
                self.traffic_detector = RealTimeTrafficLightDetector()
                print("✓ Traffic light detection system initialized")
            except Exception as e:
                print(f"✗ Traffic light system failed: {e}")
                self.traffic_detector = None
        else:
            self.traffic_detector = None
    
    def _initialize_processing_systems(self):
        """Initialize LLM and TTS processing systems"""
        # Use direct TTS initialization for immediate speech
        try:
            import pyttsx3
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
            self.tts_engine.setProperty('volume', 0.9)
            print("✓ Direct TTS engine initialized")
        except Exception as e:
            print(f"✗ Direct TTS initialization failed: {e}")
            self.tts_engine = None
        
        # Use OCR1 LLM and TTS (simpler and more reliable)
        if OCR1_FUNCTIONS_AVAILABLE:
            try:
                self.text_processor = OCR1TextProcessor(TOGETHER_API_KEY)
                self.tts_handler = OCR1TTSHandler(rate=TTS_RATE, volume=TTS_VOLUME)
                print("✓ LLM and TTS systems initialized")
            except Exception as e:
                print(f"✗ LLM/TTS initialization failed: {e}")
                self.text_processor = None
                self.tts_handler = None
        else:
            self.text_processor = None
            self.tts_handler = None
    
    def _start_speech_thread(self):
        """Start the speech processing thread"""
        def speech_worker():
            while True:
                try:
                    message = self.speech_queue.get(timeout=1)
                    if message is None:  # Shutdown signal
                        break
                    
                    if message.strip():
                        print(f"\n🔊 IMMEDIATE SPEECH: {message}")
                        
                        # Use direct TTS engine for immediate speech
                        if self.tts_engine:
                            try:
                                self.tts_engine.say(message)
                                self.tts_engine.runAndWait()
                            except Exception as e:
                                print(f"✗ Direct TTS error: {e}")
                        
                        # Also try the handler if available
                        elif self.tts_handler:
                            self.tts_handler.speak(message)
                    
                    self.speech_queue.task_done()
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"✗ Speech thread error: {e}")
        
        self.speech_thread = threading.Thread(target=speech_worker, daemon=True)
        self.speech_thread.start()
        print("✓ Speech thread started")
    
    def _process_objects(self, frame):
        """Process object detection (simplified version)"""
        if not self.object_model:
            return None
        
        try:
            results = self.object_model.predict(
                source=frame,
                stream=False,
                conf=0.5,
                imgsz=640,
                verbose=False,
                save=False
            )
            
            detections = []
            for r in results:
                if r.boxes is not None:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        confidence = float(box.conf[0])
                        
                        if confidence > 0.5:
                            x1, y1, x2, y2 = box.xyxy[0]
                            label = self.object_classes[cls]
                            
                            detections.append({
                                'label': label,
                                'confidence': confidence,
                                'bbox': [int(x1), int(y1), int(x2), int(y2)]
                            })
            
            # Simple scene description
            if detections:
                if len(detections) == 1:
                    scene_description = f"a {detections[0]['label']} in front of you"
                else:
                    labels = [d['label'] for d in detections[:3]]  # Limit to 3 objects
                    scene_description = f"{', '.join(labels)} in front of you"
                
                # Check if scene changed
                if scene_description != self.last_object_scene:
                    self.last_object_scene = scene_description
                    return scene_description
            
            return None
            
        except Exception as e:
            print(f"✗ Object processing error: {e}")
            return None
    
    def _process_ocr(self, frame):
        """Process OCR text detection (from ocr_order.py logic)"""
        if not self.ocr:
            return None
        
        try:
            results = self.ocr.ocr(frame, cls=True)
            texts = []
            
            if results and results[0]:
                for line in results[0]:
                    if line and len(line) > 1:
                        if isinstance(line[1], tuple):
                            text = line[1][0]
                            confidence = line[1][1]
                        else:
                            text = line[1]
                            confidence = 0.0
                        
                        if confidence > 0.3 and text.strip():
                            texts.append(text.strip())
            
            # Check if new texts detected
            if texts and texts != self.last_ocr_texts:
                self.last_ocr_texts = texts.copy()
                
                # Process with LLM if available
                if self.text_processor:
                    combined_text = self.text_processor.combine_texts(texts)
                    if combined_text:
                        return f"Text detected: {combined_text}"
                
                # Fallback
                return f"Text says: {', '.join(texts)}"
            
            return None
            
        except Exception as e:
            print(f"✗ OCR processing error: {e}")
            return None
    
    def _process_traffic_light(self, frame):
        """Process traffic light detection (from realtime_traffic_light_system.py logic)"""
        if not self.traffic_detector:
            return None
        
        try:
            # Use the traffic detector's process_frame method
            result = self.traffic_detector.process_frame(frame)
            
            current_color = result.get('current_color')
            if current_color and current_color != self.last_traffic_status:
                self.last_traffic_status = current_color
                
                # Get speech message from traffic detector
                if hasattr(self.traffic_detector, 'speech_engine'):
                    speech_messages = self.traffic_detector.speech_engine.speech_messages
                    if current_color in speech_messages:
                        return speech_messages[current_color]
                
                # Fallback
                return f"Traffic light is {current_color}"
            
            return None
            
        except Exception as e:
            print(f"✗ Traffic light processing error: {e}")
            return None
    
    def _queue_speech(self, message):
        """Queue message for immediate speech"""
        if message and message.strip():
            try:
                self.speech_queue.put_nowait(message)
            except queue.Full:
                # If queue is full, skip this message
                pass
    
    def run(self):
        """Main execution loop with immediate speech feedback"""
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print(f"✗ Cannot open camera {self.camera_id}")
            return
        
        # Start speech thread
        self._start_speech_thread()
        
        # Test speech system
        print(f"\n🧪 Testing speech system...")
        self._queue_speech("Live vision pipeline started. Speech system is working.")
        time.sleep(2)  # Wait for speech to complete
        
        print(f"\n🚀 Starting Live Vision Pipeline")
        print(f"📹 Camera {self.camera_id} initialized")
        print(f"🎤 Immediate speech feedback enabled")
        print(f"🔍 Multi-modal detection active")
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
                
                # Process all systems and queue speech immediately
                if frame_count % 10 == 0:  # Process every 10th frame for performance
                    
                    # Object detection
                    if self.object_model:
                        obj_result = self._process_objects(frame)
                        if obj_result:
                            self._queue_speech(obj_result)
                    
                    # OCR detection
                    if self.ocr:
                        ocr_result = self._process_ocr(frame)
                        if ocr_result:
                            self._queue_speech(ocr_result)
                    
                    # Traffic light detection
                    if self.traffic_detector:
                        traffic_result = self._process_traffic_light(frame)
                        if traffic_result:
                            self._queue_speech(traffic_result)
                
                # Draw frame info
                self._draw_frame_info(frame, frame_count)
                
                # Display frame
                cv2.imshow("Live Vision Pipeline", frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.1)
                    
        except KeyboardInterrupt:
            print("\n🛑 Stopping pipeline...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            # Shutdown speech thread
            if self.speech_queue:
                self.speech_queue.put(None)  # Shutdown signal
            
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Live Vision Pipeline stopped")
    
    def _draw_frame_info(self, frame, frame_count):
        """Draw frame information"""
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Queue: {self.speech_queue.qsize()}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "LIVE FEEDBACK MODE", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main entry point"""
    print("=" * 60)
    print("🌟 Live Vision Pipeline")
    print("=" * 60)
    print("Real-time multi-modal detection with immediate speech feedback")
    print("Imports functions from:")
    print("  ✓ detect.py - Object detection")
    print("  ✓ ocr_order.py - OCR processing")
    print("  ✓ ocr1_llm.py - LLM and TTS")
    print("  ✓ realtime_traffic_light_system.py - Traffic detection")
    print("=" * 60)
    
    # Check system availability
    if not any([DETECT_FUNCTIONS_AVAILABLE, OCR_FUNCTIONS_AVAILABLE, TRAFFIC_FUNCTIONS_AVAILABLE]):
        print("\n❌ No detection systems available. Please check imports.")
        return
    
    # Initialize and run pipeline
    try:
        pipeline = LiveVisionPipeline(camera_id=0)
        pipeline.run()
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
