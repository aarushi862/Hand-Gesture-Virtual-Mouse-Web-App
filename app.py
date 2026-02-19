import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from flask import Flask, render_template, Response

app = Flask(__name__)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Screen dimensions
screen_width, screen_height = pyautogui.size()

# Global variables for smooth mouse movement
prev_screen_x, prev_screen_y = 0, 0
curr_screen_x, curr_screen_y = 0, 0
smoothing_factor = 5  # Higher = smoother
frame_reduction = 100 # Frame reduction for mapping acting area

def generate_frames():
    global prev_screen_x, prev_screen_y, curr_screen_x, curr_screen_y
    
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        # Flip frame horizontally for mirror effect and convert to RGB
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame with MediaPipe
        results = hands.process(frame_rgb)
        
        frame_height, frame_width, _ = frame.shape
        
        # Draw rectangle for active mouse control area
        cv2.rectangle(frame, (frame_reduction, frame_reduction), 
                     (frame_width - frame_reduction, frame_height - frame_reduction),
                     (0, 255, 0), 2)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Get landmarks for Index Finger Tip (8) and Thumb Tip (4)
                landmarks = hand_landmarks.landmark
                
                # Coordinates
                index_x = landmarks[8].x
                index_y = landmarks[8].y
                thumb_x = landmarks[4].x
                thumb_y = landmarks[4].y
                
                # specific coordinates for drawing
                cx, cy = int(index_x * frame_width), int(index_y * frame_height)
                tx, ty = int(thumb_x * frame_width), int(thumb_y * frame_height)
                
                cv2.circle(frame, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(frame, (tx, ty), 10, (255, 0, 255), cv2.FILLED)
                
                # === Mouse Movement ===
                # Check if index finger is in the active box
                # Interpolate coordinates
                x3 = np.interp(cx, (frame_reduction, frame_width - frame_reduction), (0, screen_width))
                y3 = np.interp(cy, (frame_reduction, frame_height - frame_reduction), (0, screen_height))
                
                # Smoothen values
                curr_screen_x = prev_screen_x + (x3 - prev_screen_x) / smoothing_factor
                curr_screen_y = prev_screen_y + (y3 - prev_screen_y) / smoothing_factor
                
                # Move Mouse
                try:
                    pyautogui.moveTo(curr_screen_x, curr_screen_y)
                except pyautogui.FailSafeException:
                    pass
                
                prev_screen_x, prev_screen_y = curr_screen_x, curr_screen_y
                
                # === Mouse Click ===
                # Calculate distance between index and thumb
                distance = np.hypot(cx - tx, cy - ty)
                
                # If distance is small, click
                if distance < 30:
                    cv2.circle(frame, ((cx + tx) // 2, (cy + ty) // 2), 15, (0, 255, 0), cv2.FILLED)
                    pyautogui.click()
                    cv2.putText(frame, "Click", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
