"""
Video processing module for keyframe extraction.
"""
import cv2
import numpy as np
from typing import Optional
import streamlit as st

from ..models import VideoSegment


class VideoProcessor:
    """Handles video processing and keyframe extraction."""
    
    @staticmethod
    def extract_keyframe(video_path: str, timestamp: float) -> Optional[np.ndarray]:
        """
        Extract a single frame from video at given timestamp.
        
        Args:
            video_path: Path to video file
            timestamp: Time in seconds to extract frame
            
        Returns:
            Frame as numpy array (RGB) or None if extraction fails
        """
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                st.error(f"Failed to open video: {video_path}")
                return None
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_number = int(timestamp * fps)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            
            if ret and frame is not None:
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return frame
            else:
                return None
                
        except Exception as e:
            st.error(f"Error extracting keyframe at {timestamp}s: {e}")
            return None
        finally:
            if cap is not None:
                cap.release()
    
    @staticmethod
    def save_keyframe(frame: np.ndarray, output_path: str) -> bool:
        """
        Save frame as image file.
        
        Args:
            frame: Frame as numpy array (RGB)
            output_path: Path to save image
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(output_path, frame_bgr)
            return success
        except Exception as e:
            st.error(f"Error saving keyframe: {e}")
            return False
    
    def extract_and_save_keyframes(
        self, 
        video_path: str, 
        segments: list[VideoSegment], 
        output_dir: str
    ) -> list[VideoSegment]:
        """
        Extract and save keyframes for all segments.
        
        Args:
            video_path: Path to video file
            segments: List of VideoSegment objects
            output_dir: Directory to save keyframes
            
        Returns:
            Updated list of segments with keyframe paths
        """
        for idx, segment in enumerate(segments):
            mid_timestamp = segment.mid_timestamp
            frame = self.extract_keyframe(video_path, mid_timestamp)
            
            if frame is not None:
                keyframe_path = f"{output_dir}/frame_{idx}.jpg"
                if self.save_keyframe(frame, keyframe_path):
                    segment.keyframe_path = keyframe_path
        
        return segments
