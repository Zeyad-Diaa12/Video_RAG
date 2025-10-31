"""
Audio processing module for video RAG
Handles audio extraction and transcription
"""
import subprocess
import os
from typing import List, Optional
import whisper
import whisper.audio
import streamlit as st
from imageio_ffmpeg import get_ffmpeg_exe

from ..models import VideoSegment
from ..config import AUDIO_SAMPLE_RATE, AUDIO_CHANNELS, WHISPER_MODEL


class AudioProcessor:
    """Handles audio extraction and transcription."""
    
    def __init__(self):
        self._whisper_model = None
        # Set FFmpeg path for Whisper
        self._setup_ffmpeg_path()
    
    def _setup_ffmpeg_path(self):
        try:
            ffmpeg_path = get_ffmpeg_exe()
            original_load_audio = whisper.audio.load_audio
            
            def patched_load_audio(file: str, sr: int = 16000):
                import numpy as np
                
                cmd = [
                    ffmpeg_path,
                    "-nostdin",
                    "-threads", "0",
                    "-i", file,
                    "-f", "s16le",
                    "-ac", "1",
                    "-acodec", "pcm_s16le",
                    "-ar", str(sr),
                    "-"
                ]
                
                try:
                    out = subprocess.run(cmd, capture_output=True, check=True).stdout
                except subprocess.CalledProcessError as e:
                    raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e
                
                return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
            
            whisper.audio.load_audio = patched_load_audio
            
        except Exception as e:
            st.warning(f"Could not setup FFmpeg path: {e}")
    
    @property
    def whisper_model(self):
        """Lazy load Whisper model."""
        if self._whisper_model is None:
            with st.spinner("Loading Whisper model..."):
                self._whisper_model = whisper.load_model(WHISPER_MODEL)
        return self._whisper_model
    
    def extract_audio(self, video_path: str, output_path: str) -> bool:
        """
        Extract audio from video using ffmpeg.

        """
        try:
            # Use ffmpeg from imageio-ffmpeg package
            ffmpeg_path = get_ffmpeg_exe()
            st.info(f"Using FFmpeg from: {ffmpeg_path}")
            
            cmd = [
                ffmpeg_path, '-i', video_path,
                '-vn', '-acodec', 'pcm_s16le',
                '-ar', str(AUDIO_SAMPLE_RATE),
                '-ac', str(AUDIO_CHANNELS),
                output_path, '-y'
            ]
            
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            # Verify output file was created
            if not os.path.exists(output_path):
                st.error(f"FFmpeg ran but output file not created: {output_path}")
                return False
                
            return True
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if e.stderr else str(e)
            st.error(f"Error extracting audio: {error_msg}")
            return False
        except Exception as e:
            st.error(f"FFmpeg error: {str(e)}")
            return False
    
    def transcribe_audio(self, audio_path: str) -> List[VideoSegment]:
        """
        Transcribe audio using Whisper with timestamps.

        """
        try:
            # Verify audio file exists
            if not os.path.exists(audio_path):
                st.error(f"Audio file not found: {audio_path}")
                return []
            
            st.info(f"Transcribing audio file: {audio_path}")
            st.info(f"File size: {os.path.getsize(audio_path)} bytes")
            
            with st.spinner("Transcribing audio..."):
                result = self.whisper_model.transcribe(audio_path, verbose=False, fp16=False)
            
            segments = []
            for segment in result['segments']:
                segments.append(VideoSegment(
                    start=segment['start'],
                    end=segment['end'],
                    text=segment['text'].strip()
                ))
            
            st.success(f"Transcribed {len(segments)} segments")
            return segments
        except Exception as e:
            import traceback
            st.error(f"Error transcribing audio: {e}")
            st.error(f"Traceback: {traceback.format_exc()}")
            return []
