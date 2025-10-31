import cv2
import numpy as np
import time,os
from gtts import gTTS
import pygame
import threading
import queue

net=cv2.dnn.readNet("YOLOv3\yolov3.weights","YOLOv3\yolov3.cfg")

with open("YOLOv3\coco.names",'r') as f:               
    classes=[line.strip() for line in f]

layer_names=net.getLayerNames()

unconnected_out_layers = net.getUnconnectedOutLayers()
if len(unconnected_out_layers.shape) == 1:
    output_layers = [layer_names[i - 1] for i in unconnected_out_layers]
else:
    output_layers = [layer_names[i[0] - 1] for i in unconnected_out_layers]

pygame.mixer.init()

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
                time.sleep(1)
                try:
                    os.remove(file_path)
                    print(f"Deleted audio file (retry): {file_path}")
                except:
                    print(f"Failed to delete {file_path} - will be cleaned up later")
                
    except Exception as e:
        print(f"Audio playback error: {e}")
        if file_path.startswith('voice') and file_path.endswith('.mp3'):
            try:
                os.remove(file_path)
            except:
                pass

cap=cv2.VideoCapture(0)
frame_no=0
inc=0
last_audio_time = 0
last_detected_objects = set()

while True:
    start_time=time.time()
    _,frame=cap.read()
    frame_no+=1
    class_ids=[]
    confidences=[]
    detect_obj=0
    
    height,width = frame.shape[:2]

    blob=cv2.dnn.blobFromImage(frame,0.00392,(416,416),(0,0,0),True,crop=False)
                  
    net.setInput(blob)

    outputs = net.forward(output_layers)
   
    boxes = []
    for out in outputs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.6:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                class_ids.append(class_id)
                confidences.append(float(confidence))

    current_objects = set()
    if class_ids:
        for class_id in class_ids:
            label = classes[class_id]
            current_objects.add(label)
            print(f"{label} {confidences[class_ids.index(class_id)]*100:.1f}%")
    
    objects_changed = current_objects != last_detected_objects
    
    if objects_changed:
        voice = "no object detected"
        if current_objects:
            first_object = list(current_objects)[0]
            voice = str(first_object) + " in front of you"
        
        file_path='voice{}.mp3'.format(inc)
        inc+=1
        sound=gTTS(text=voice,lang='en')
        sound.save(file_path)
        if current_objects:
            play_audio_simple(file_path)
        else:
            play_audio_simple('no_obj.mp3')
        
        last_detected_objects = current_objects.copy()
        print(f"Objects changed! Announcing: {voice}")
    else:
        if current_objects:
            print(f"Same objects detected: {', '.join(current_objects)}")
        else:
            print("No objects detected")
    
    if len(boxes) > 0:
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                confidence = confidences[i]
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                text = f"{label}: {confidence:.2f}"
                cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imshow("Real-Time Object Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    end_time=time.time()
    elapsed=end_time-start_time
    print(1/elapsed)
cap.release()
cv2.destroyAllWindows()