"""
Video processing pipeline orchestrator.
"""
import os
import tempfile
from typing import Optional, Tuple
import streamlit as st

from ..models import VideoSegment
from ..processors import AudioProcessor, VideoProcessor, EmbeddingGenerator
from ..database import VectorDatabase
from ..config import COLLECTION_NAME


class VideoPipeline:
    """Orchestrates the video processing pipeline."""
    
    def __init__(self):
        self.audio_processor = AudioProcessor()
        self.video_processor = VideoProcessor()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_db = VectorDatabase()
        self.temp_dir = None
    
    def _setup_temp_directory(self) -> str:
        """Create and return temporary directory path."""
        if self.temp_dir is None:
            self.temp_dir = tempfile.mkdtemp()
        return self.temp_dir
    
    def _save_uploaded_video(self, video_file, temp_dir: str) -> str:
        """
        Save uploaded video to temporary directory.
        
        """
        video_path = os.path.join(temp_dir, "video.mp4")
        with open(video_path, "wb") as f:
            f.write(video_file.read())
        return video_path
    
    def process_video(
        self, 
        video_file, 
        progress_callback=None
    ) -> Tuple[bool, Optional[str], Optional[list[VideoSegment]]]:
        """
        Process video through the complete pipeline.

        """
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Setup and save video
            status_text.text("Step 1/5: Saving video...")
            progress_bar.progress(0.1)
            
            temp_dir = self._setup_temp_directory()
            video_path = self._save_uploaded_video(video_file, temp_dir)
            
            # Step 2: Extract audio
            status_text.text("Step 2/5: Extracting audio...")
            progress_bar.progress(0.2)
            
            audio_path = os.path.join(temp_dir, "audio.wav")
            if not self.audio_processor.extract_audio(video_path, audio_path):
                st.error("Failed to extract audio from video")
                return False, None, None
            
            # Verify audio file was created
            if not os.path.exists(audio_path):
                st.error(f"Audio file was not created at: {audio_path}")
                return False, None, None
            
            # Step 3: Transcribe audio
            status_text.text("Step 3/5: Transcribing audio with Whisper...")
            progress_bar.progress(0.4)
            
            segments = self.audio_processor.transcribe_audio(audio_path)
            if not segments:
                st.error("Failed to transcribe audio or no speech detected")
                return False, None, None
            
            # Step 4: Extract keyframes
            status_text.text(f"Step 4/5: Extracting {len(segments)} keyframes...")
            progress_bar.progress(0.6)
            
            keyframes_dir = os.path.join(temp_dir, "keyframes")
            os.makedirs(keyframes_dir, exist_ok=True)
            
            segments = self.video_processor.extract_and_save_keyframes(
                video_path, segments, keyframes_dir
            )
            
            # Step 5: Create embeddings and store
            status_text.text("Step 5/5: Creating embeddings and indexing...")
            progress_bar.progress(0.8)
            
            texts = [seg.text for seg in segments]
            embeddings = self.embedding_generator.create_embeddings(texts)
            
            if not embeddings:
                return False, None, None
            
            # Store in vector database
            st.info(f"Creating collection '{COLLECTION_NAME}' and storing {len(segments)} segments...")
            
            if not self.vector_db.create_collection(COLLECTION_NAME):
                st.error("Failed to create collection")
                return False, None, None
            
            if not self.vector_db.insert_segments(COLLECTION_NAME, segments, embeddings):
                st.error("Failed to insert segments")
                return False, None, None
            
            # Verify collection has data
            count = self.vector_db.get_collection_count(COLLECTION_NAME)
            st.success(f"Successfully indexed {count} segments in vector database")
            
            # Complete
            progress_bar.progress(1.0)
            status_text.text("✅ Video processing complete!")
            
            return True, video_path, segments
            
        except Exception as e:
            st.error(f"Error in video processing pipeline: {e}")
            return False, None, None
    
    def search_and_answer(
        self, 
        query: str, 
        top_k: int = 5
    ) -> Optional[list]:
        """
        Search for relevant segments.
        
        """
        try:
            # Check if collection exists
            if not self.vector_db.collection_exists(COLLECTION_NAME):
                st.error("No video has been processed yet. Please upload and process a video first.")
                return None
            
            # Create query embedding
            query_embedding = self.embedding_generator.create_single_embedding(query)
            
            if not query_embedding:
                st.error("Failed to create query embedding")
                return None
            
            # Search for similar segments
            search_results = self.vector_db.search(
                COLLECTION_NAME, 
                query_embedding, 
                top_k=top_k
            )
            
            if not search_results:
                st.warning("No relevant segments found")
                return None
            
            return search_results
            
        except Exception as e:
            st.error(f"Error in search: {e}")
            import traceback
            st.error(traceback.format_exc())
            return None
