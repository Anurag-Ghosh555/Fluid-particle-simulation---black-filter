import cv2
import numpy as np
from matplotlib import pyplot as plt
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

st.title("Fluid Particle Simulation")

st.write("--- Checking for available cameras ---")
camerathere = []
cap = cv2.VideoCapture()
def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges_w = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return edges_w

class FluidProcessor(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        processed_img = process_frame(img)
        return processed_img
    
webrtc_streamer(
    key="fluid-live",
    video_processor_factory=FluidProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    }
)