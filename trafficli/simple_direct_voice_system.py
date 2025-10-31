#!/usr/bin/env python3
"""
Simple Direct Voice System for Traffic Light Detection

This version uses direct speech calls without complex threading to ensure
the correct instructions are spoken.
"""

import re
import time
import pyttsx3
import threading
from datetime import datetime


class SimpleDirectVoiceSystem:
    """
    A simple voice system that speaks directly without complex queuing.
    """
    
    def __init__(self, confidence_threshold: float = 0.4, cooldown_seconds: float = 2.0):
        """
        Initialize the simple direct voice system.
        """
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds
        
        # State tracking
        self.last_color = None
        self.last_speech_time = 0
        
        # Initialize speech engine
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 1.0)
        
        # Test speech
        print("Testing speech engine...")
        self.engine.say("Voice system ready")
        self.engine.runAndWait()
        print("Speech test completed")
        
        # Instructions
        self.instructions = {
            'red': "Stop! Red light detected.",
            'yellow': "Caution! Yellow light detected. Prepare to stop.",
            'green': "Go! Green light detected. Safe to proceed."
        }
        
        # Change notifications
        self.change_instructions = {
            'red': "Traffic light changed to red. Stop immediately!",
            'yellow': "Traffic light changed to yellow. Prepare to stop!",
            'green': "Traffic light changed to green. You may proceed!"
        }
        
        print("Simple Direct Voice System Ready")
        print(f"Confidence Threshold: {confidence_threshold}")
        print(f"Cooldown: {cooldown_seconds} seconds")
        print("-" * 50)
    
    def speak_direct(self, text):
        """Speak text directly and immediately."""
        try:
            print(f"SPEAKING DIRECTLY: {text}")
            self.engine.say(text)
            self.engine.runAndWait()
            print(f"SPOKE SUCCESSFULLY: {text}")
        except Exception as e:
            print(f"SPEECH ERROR: {e}")
    
    def process_detection(self, color, confidence):
        """Process a detection and speak if appropriate."""
        if confidence < self.confidence_threshold:
            print(f"Confidence too low: {confidence:.2f} < {self.confidence_threshold}")
            return
        
        current_time = time.time()
        
        # Check if this is a color change
        is_change = (self.last_color is not None and self.last_color != color)
        
        # Check cooldown
        time_since_last = current_time - self.last_speech_time
        
        print(f"Processing: {color} (confidence: {confidence:.2f})")
        print(f"Last color: {self.last_color}")
        print(f"Is change: {is_change}")
        print(f"Time since last speech: {time_since_last:.1f} seconds")
        
        if is_change and time_since_last > 0.5:
            # Color change - speak it
            instruction = self.change_instructions.get(color, "")
            if instruction:
                print(f"*** COLOR CHANGE: {self.last_color} -> {color} ***")
                self.speak_direct(instruction)
                self.last_speech_time = current_time
                self.last_color = color
            else:
                print(f"No instruction found for color change: {color}")
                
        elif self.last_color is None:
            # First detection
            instruction = self.instructions.get(color, "")
            if instruction:
                print(f"*** FIRST DETECTION: {color} ***")
                self.speak_direct(instruction)
                self.last_speech_time = current_time
                self.last_color = color
            else:
                print(f"No instruction found for first detection: {color}")
                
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
            # For simplicity, assume confidence is high enough
            self.process_detection(detected_color, 0.8)
        else:
            print("No color detected in line")


def test_simple_direct_system():
    """Test the simple direct system."""
    print("Testing Simple Direct Voice System")
    print("=" * 50)
    
    system = SimpleDirectVoiceSystem(confidence_threshold=0.4, cooldown_seconds=1.0)
    
    # Test data
    test_detections = [
        ("green", 0.8),
        ("yellow", 0.7),
        ("red", 0.9),
        ("green", 0.6),
    ]
    
    print("Testing direct detection processing...")
    for color, confidence in test_detections:
        print(f"\n{'='*50}")
        print(f"Testing: {color} (confidence: {confidence})")
        system.process_detection(color, confidence)
        time.sleep(3)  # Wait to hear speech
    
    print("\nTest completed!")


if __name__ == "__main__":
    test_simple_direct_system()
