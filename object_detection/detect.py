import cv2
import numpy as np
import time
import os
from gtts import gTTS
import pygame
import threading
from collections import defaultdict
from ultralytics import YOLO

# Load YOLOv8 model
try:
    model = YOLO("yolov8n.pt")
    print("✓ Loaded YOLOv8n model (Ultralytics)")
    classes = model.names
    print(f"✓ Available classes: {len(classes)}")
except Exception as e:
    print(f"X YOLOv8 loading failed: {e}")
    print("\nPlease install ultralytics:")
    print("pip install ultralytics")
    exit(1)

pygame.mixer.init()

# Relationship rules for contextual descriptions
HELD_ITEMS = ['cell phone', 'phone', 'cup', 'bottle', 'book', 'remote', 'knife', 'spoon', 'fork']
SITTING_OBJECTS = ['chair', 'couch', 'bench', 'bed']
VEHICLES = ['car', 'bus', 'truck', 'bicycle', 'motorcycle']
ANIMALS = ['dog', 'cat', 'bird', 'horse', 'sheep', 'cow']

def calculate_distance(box1, box2):
    """Calculate distance between centers of two boxes"""
    x1_center = (box1[0] + box1[2]) / 2
    y1_center = (box1[1] + box1[3]) / 2
    x2_center = (box2[0] + box2[2]) / 2
    y2_center = (box2[1] + box2[3]) / 2
    return np.sqrt((x1_center - x2_center)**2 + (y1_center - y2_center)**2)

def is_inside_or_near(small_box, large_box, threshold=0.3):
    """Check if small box is inside or very near large box"""
    # Check if center of small box is inside large box
    small_center_x = (small_box[0] + small_box[2]) / 2
    small_center_y = (small_box[1] + small_box[3]) / 2
    
    if (large_box[0] <= small_center_x <= large_box[2] and 
        large_box[1] <= small_center_y <= large_box[3]):
        return True
    
    # Check if very close
    distance = calculate_distance(small_box, large_box)
    large_box_size = max(large_box[2] - large_box[0], large_box[3] - large_box[1])
    return distance < large_box_size * threshold

def generate_scene_description(detections):
    """Generate a natural language description of the scene"""
    if not detections:
        return "no objects detected"
    
    # Group detections by class
    objects_dict = defaultdict(list)
    for det in detections:
        objects_dict[det['label']].append(det)
    
    # Count objects
    object_counts = {label: len(items) for label, items in objects_dict.items()}
    
    # Build contextual relationships
    people = objects_dict.get('person', [])
    descriptions = []
    processed_objects = set()
    
    # Analyze each person and their relationships
    for person in people:
        person_desc_parts = []
        person_items = []
        person_near = []
        
        # Check for objects held by or near the person
        for label, items in objects_dict.items():
            if label == 'person':
                continue
                
            for item in items:
                item_id = f"{label}_{item['box']}"
                if item_id in processed_objects:
                    continue
                
                # Check if item is held (inside or very close to person box)
                if is_inside_or_near(item['box'], person['box'], threshold=0.4):
                    if label in HELD_ITEMS:
                        person_items.append(label)
                    elif label in SITTING_OBJECTS:
                        person_near.append(f"sitting on a {label}")
                    else:
                        person_items.append(label)
                    processed_objects.add(item_id)
        
        # Build person description
        if person_items:
            if len(person_items) == 1:
                person_desc_parts.append(f"a person holding a {person_items[0]}")
            else:
                items_str = ", ".join(person_items[:-1]) + f" and {person_items[-1]}"
                person_desc_parts.append(f"a person with {items_str}")
        elif person_near:
            person_desc_parts.append(f"a person {person_near[0]}")
        else:
            person_desc_parts.append("a person")
        
        if person_desc_parts:
            descriptions.append(" ".join(person_desc_parts))
    
    # Add remaining objects not associated with people
    remaining_objects = []
    for label, items in objects_dict.items():
        if label == 'person':
            continue
        
        for item in items:
            item_id = f"{label}_{item['box']}"
            if item_id not in processed_objects:
                remaining_objects.append(label)
    
    # Count and describe remaining objects
    remaining_counts = defaultdict(int)
    for obj in remaining_objects:
        remaining_counts[obj] += 1
    
    # Add remaining objects to description
    for label, count in remaining_counts.items():
        if count == 1:
            if label in VEHICLES:
                descriptions.append(f"a {label} nearby")
            elif label in ANIMALS:
                descriptions.append(f"a {label}")
            else:
                descriptions.append(f"a {label}")
        else:
            descriptions.append(f"{count} {label}s")
    
    # Combine all descriptions
    if len(descriptions) == 0:
        return "scene ahead"
    elif len(descriptions) == 1:
        return descriptions[0] + " in front of you"
    elif len(descriptions) == 2:
        return f"{descriptions[0]} and {descriptions[1]} in front of you"
    else:
        main_desc = ", ".join(descriptions[:-1])
        return f"{main_desc}, and {descriptions[-1]} in front of you"

def play_audio_simple(file_path):
    """Play audio file and delete it after playback"""
    try:
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()
        time.sleep(0.2)
        
        if file_path.startswith('voice') and file_path.endswith('.mp3'):
            try:
                os.remove(file_path)
                print(f"Deleted audio file: {file_path}")
            except Exception as e:
                print(f"Could not delete {file_path}: {e}")
    except Exception as e:
        print(f"Audio playback error: {e}")

# Initialize camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

frame_no = 0
inc = 0
last_scene_description = ""
scene_stable_count = 0
STABILITY_THRESHOLD = 5  # Frames before announcing change

print("🚀 Starting Real-Time Scene Description with YOLOv8")
print("📹 Camera initialized")
print("🎤 Voice announcements enabled")
print("🔍 Contextual scene analysis active")
print("Press 'q' to quit")
print("-" * 50)

while True:
    start_time = time.time()
    ret, frame = cap.read()
    
    if not ret:
        print("❌ Failed to read from camera")
        break
        
    frame_no += 1
    
    # Run YOLOv8 inference
    results = model.predict(
        source=frame,
        stream=False,
        conf=0.5,
        imgsz=640,
        verbose=False,
        save=False
    )
    
    # Process detections
    detections = []
    boxes = []
    confidences = []
    class_ids = []
    
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls = int(box.cls[0])
                confidence = float(box.conf[0])
                
                if confidence > 0.5:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    label = classes[cls]
                    
                    detections.append({
                        'label': label,
                        'confidence': confidence,
                        'box': [x1, y1, x2, y2]
                    })
                    
                    boxes.append([x1, y1, x2-x1, y2-y1])
                    confidences.append(confidence)
                    class_ids.append(cls)
    
    # Generate scene description
    current_scene = generate_scene_description(detections)
    
    # Check if scene changed significantly
    if current_scene != last_scene_description:
        scene_stable_count = 0
    else:
        scene_stable_count += 1
    
    # Announce if scene is stable and different from last announcement
    if scene_stable_count == STABILITY_THRESHOLD and current_scene != last_scene_description:
        file_path = f'voice{inc}.mp3'
        inc += 1
        
        try:
            sound = gTTS(text=current_scene, lang='en', slow=False)
            sound.save(file_path)
            
            print(f"\n🔊 ANNOUNCING: {current_scene}")
            print("-" * 50)
            
            # Play in a separate thread to avoid blocking
            threading.Thread(target=play_audio_simple, args=(file_path,), daemon=True).start()
            
            last_scene_description = current_scene
            
        except Exception as e:
            print(f"❌ Audio generation error: {e}")
    
    # Print current detection summary
    if frame_no % 10 == 0:  # Every 10 frames
        print(f"Frame {frame_no}: {current_scene}")
    
    # Draw detections
    if len(boxes) > 0:
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                confidence = confidences[i]
                
                # Color coding: green for people, blue for objects
                color = (0, 255, 0) if label == 'person' else (255, 0, 0)
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                text = f"{label}: {confidence:.2f}"
                cv2.putText(frame, text, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Draw performance info
    fps = 1 / (time.time() - start_time)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Objects: {len(detections)}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw current scene description on frame
    y_offset = frame.shape[0] - 30
    cv2.putText(frame, current_scene[:80], (10, y_offset), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    cv2.imshow("Scene Description System (YOLOv8)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("✅ Scene description system stopped")