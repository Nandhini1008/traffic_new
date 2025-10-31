#!/usr/bin/env python3
"""
Camera Availability Checker
===========================
Check which cameras are available and their properties
"""

import cv2
import numpy as np
import time

def check_camera_availability():
    """Check all available cameras and their properties"""
    print("🔍 Checking Camera Availability...")
    print("=" * 50)
    
    available_cameras = []
    max_cameras_to_check = 10  # Check up to 10 cameras
    
    for camera_id in range(max_cameras_to_check):
        print(f"\n📹 Testing Camera {camera_id}...")
        
        try:
            # Try to open camera
            cap = cv2.VideoCapture(camera_id)
            
            if not cap.isOpened():
                print(f"  ❌ Camera {camera_id}: Not available")
                continue
            
            # Test if we can read a frame
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"  ❌ Camera {camera_id}: Cannot read frames")
                cap.release()
                continue
            
            # Get camera properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            backend = cap.getBackendName()
            
            print(f"  ✅ Camera {camera_id}: Available")
            print(f"     Resolution: {width}x{height}")
            print(f"     FPS: {fps}")
            print(f"     Backend: {backend}")
            
            available_cameras.append({
                'id': camera_id,
                'width': width,
                'height': height,
                'fps': fps,
                'backend': backend
            })
            
            cap.release()
            
        except Exception as e:
            print(f"  ❌ Camera {camera_id}: Error - {e}")
            continue
    
    print("\n" + "=" * 50)
    print("📊 Camera Summary:")
    print("=" * 50)
    
    if available_cameras:
        print(f"✅ Found {len(available_cameras)} available camera(s):")
        for cam in available_cameras:
            print(f"  📹 Camera {cam['id']}: {cam['width']}x{cam['height']} @ {cam['fps']} FPS")
        
        # Recommend best camera
        best_camera = available_cameras[0]  # Usually camera 0 is the default
        print(f"\n🎯 Recommended: Camera {best_camera['id']}")
        print(f"   Resolution: {best_camera['width']}x{best_camera['height']}")
        print(f"   FPS: {best_camera['fps']}")
        
    else:
        print("❌ No cameras found!")
        print("\nTroubleshooting:")
        print("  1. Check if camera is connected")
        print("  2. Check if camera is being used by another application")
        print("  3. Try running as administrator")
        print("  4. Check camera drivers")
    
    return available_cameras

def test_camera_live(camera_id=0, duration=5):
    """Test camera with live preview"""
    print(f"\n🎥 Testing Camera {camera_id} with live preview...")
    print(f"Duration: {duration} seconds")
    print("Press 'q' to quit early")
    
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"❌ Cannot open camera {camera_id}")
        return False
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    start_time = time.time()
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            frame_count += 1
            current_time = time.time()
            elapsed = current_time - start_time
            
            # Calculate FPS
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Draw info on frame
            cv2.putText(frame, f"Camera {camera_id}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Time: {elapsed:.1f}s", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            cv2.imshow(f'Camera {camera_id} Test', frame)
            
            # Check for quit or timeout
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 Quit by user")
                break
            
            if elapsed >= duration:
                print(f"⏰ Test completed after {duration} seconds")
                break
    
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final statistics
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n📊 Camera {camera_id} Test Results:")
        print(f"  Total frames: {frame_count}")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Average FPS: {avg_fps:.2f}")
        
        return True

def main():
    """Main function"""
    print("📹 Camera Availability Checker")
    print("=" * 50)
    
    # Check all cameras
    available_cameras = check_camera_availability()
    
    if available_cameras:
        print(f"\n🎥 Would you like to test a camera live?")
        print("Available cameras:", [cam['id'] for cam in available_cameras])
        
        try:
            choice = input("Enter camera ID to test (or 'n' to skip): ").strip()
            
            if choice.lower() != 'n' and choice.isdigit():
                camera_id = int(choice)
                if any(cam['id'] == camera_id for cam in available_cameras):
                    test_camera_live(camera_id, duration=5)
                else:
                    print(f"❌ Camera {camera_id} not available")
            else:
                print("👋 Skipping live test")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
        except Exception as e:
            print(f"❌ Error: {e}")
    else:
        print("\n❌ No cameras available for testing")

if __name__ == "__main__":
    main()


