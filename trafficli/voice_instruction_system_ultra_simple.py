#!/usr/bin/env python3
"""
Ultra-Simple Traffic Light Voice Instruction System

This version is as simple as possible to ensure speech works.
"""

import re
import time
import pyttsx3


class UltraSimpleTrafficLightVoiceSystem:
    """
    The simplest possible voice system that definitely works.
    """
    
    def __init__(self):
        """Initialize the ultra-simple voice system."""
        self.last_color = None
        self.last_speech_time = 0
        
        # Initialize speech engine
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 1.0)
        
        print("Ultra-Simple Traffic Light Voice System Ready")
        
        # Test speech
        self.engine.say("Voice system ready")
        self.engine.runAndWait()
        print("Speech test completed")
    
    def speak(self, text):
        """Speak text immediately."""
        print(f"SPEAKING: {text}")
        self.engine.say(text)
        self.engine.runAndWait()
        print(f"SPOKE: {text}")
    
    def process_detection(self, color):
        """Process a detection and speak if it's a color change."""
        current_time = time.time()
        
        print(f"Processing detection: {color}")
        print(f"Last color was: {self.last_color}")
        
        # Check if this is a color change
        is_change = (self.last_color is not None and self.last_color != color)
        
        # Check cooldown (2 seconds minimum between speeches)
        time_since_last = current_time - self.last_speech_time
        
        print(f"Is change: {is_change}")
        print(f"Time since last speech: {time_since_last:.1f} seconds")
        
        if is_change and time_since_last > 2.0:
            # This is a color change - speak it
            print(f"*** COLOR CHANGE DETECTED: {self.last_color} -> {color} ***")
            
            if color == 'red':
                message = "Traffic light changed to red. Stop immediately!"
            elif color == 'yellow':
                message = "Traffic light changed to yellow. Prepare to stop!"
            elif color == 'green':
                message = "Traffic light changed to green. You may proceed!"
            else:
                message = f"Traffic light changed to {color}"
            
            self.speak(message)
            self.last_speech_time = current_time
            self.last_color = color
            
        elif self.last_color is None:
            # First detection
            print(f"*** FIRST DETECTION: {color} ***")
            
            if color == 'red':
                message = "Red light detected. Stop!"
            elif color == 'yellow':
                message = "Yellow light detected. Prepare to stop!"
            elif color == 'green':
                message = "Green light detected. Go!"
            else:
                message = f"{color} light detected"
            
            self.speak(message)
            self.last_speech_time = current_time
            self.last_color = color
            
        else:
            print(f"SAME COLOR: {color} (no speech - cooldown or repetition)")
    
    def process_line(self, line):
        """Process a line of model output."""
        line = line.strip()
        print(f"Processing line: {line}")
        
        # Extract color
        colors = ['red', 'yellow', 'green']
        detected_color = None
        for color in colors:
            if color in line.lower():
                detected_color = color
                break
        
        if detected_color:
            print(f"Detected color: {detected_color}")
            self.process_detection(detected_color)
        else:
            print("No color detected in line")


def test_ultra_simple_system():
    """Test the ultra-simple system."""
    print("Testing Ultra-Simple Traffic Light Voice System")
    print("=" * 60)
    
    system = UltraSimpleTrafficLightVoiceSystem()
    
    # Test data
    test_lines = [
        "0: 480x640 1 green, 247.4ms",
        "1: 480x640 1 yellow, 247.4ms", 
        "2: 480x640 1 red, 247.4ms",
        "3: 480x640 1 green, 247.4ms",
    ]
    
    print("\nProcessing test data...")
    for line in test_lines:
        print(f"\n{'='*50}")
        print(f"Processing: {line}")
        system.process_line(line)
        time.sleep(3)  # Wait longer to hear speech
    
    print("\nTest completed!")


if __name__ == "__main__":
    test_ultra_simple_system()
