import cv2
import numpy as np
from matplotlib import pyplot as plt
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

import mediapipe as mp

mp_hands = mp.solutions.hands #Initializing MediaPipe Hands solution
mp_drawing = mp.solutions.drawing_utils #draawing landmarks and connections on the image 
mp_styles = mp.solutions.drawing_styles #default styles/colors for drawing hands 


st.title("Fluido")


#this concept I couldn't undnerstad properly do taking an ai help to understand and doing it.
def update_particles(hand_landmarks_list, frame):
  if hand_landmarks_list:  # simple circles near first fingertip
        # Take first hand, index finger tip (landmark 8)
        first_hand = hand_landmarks_list[0]
        if len(first_hand) >= 9:
            h, w, _ = frame.shape
            x_norm, y_norm, _ = first_hand[8]  # normalized [0,1]
            cx, cy = int(x_norm * w), int(y_norm * h)
            for r in range(10, 80, 10):
                cv2.circle(frame, (cx, cy), r, (255, 255, 0), 1)

  return frame




#now we will create a class to process the video frame

class HandTracker(VideoTransformerBase): #class that processes each video frame.
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def transform(self, frame):
        # Convert incoming frame to np array (BGR)
        img = frame.to_ndarray(format="bgr24")

        # Convert BGR -> RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = self.hands.process(img_rgb)

        hand_landmarks_list = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Collect normalized landmark coordinates
                single_hand_points = []
                for lm in hand_landmarks.landmark:
                    single_hand_points.append((lm.x, lm.y, lm.z))
                hand_landmarks_list.append(single_hand_points)

                # Draw landmarks on image
                mp_drawing.draw_landmarks(
                    img,  # draw on BGR image
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        # 🔥 Pass landmarks + frame to your "fluid/particle" function
        img = update_particles(hand_landmarks_list, img)

        return img


st.write("Allow camera and show your hand in front of the webcam.")


webrtc_streamer(
    key="hand-fluid",
    video_processor_factory=HandTracker,
    media_stream_constraints={"video": True, "audio": False},
)