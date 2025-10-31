"""
Streamlit UI components for the Video RAG application.
"""
import streamlit as st
import os
from typing import List

from ..models import SearchResult
from ..utils import format_timestamp
from ..config import MAX_SEGMENTS_DISPLAY


class VideoRAGUI:
    """Handles UI rendering for the Video RAG application."""
    
    @staticmethod
    def render_sidebar(video_processed: bool, segments: List):
        """
        Render the sidebar with status information.

        """
        st.sidebar.header("📊 Status")
        
        if video_processed:
            st.sidebar.success("✅ Video indexed")
        else:
            st.sidebar.info("No video indexed yet")
    
    @staticmethod
    def render_upload_tab():
        """Render the video upload tab."""
        st.header("Upload and Process Video")
        
        uploaded_file = st.file_uploader(
            "Choose an MP4 video file", 
            type=['mp4', 'avi', 'mov']
        )
        
        return uploaded_file
    
    @staticmethod
    def render_video_player(video_source):
        """
        Render video player.
        
        Args:
            video_source: Video file or path
        """
        st.video(video_source)
    
    @staticmethod
    def render_process_button() -> bool:
        """
        Render process button.
        
        Returns:
            True if button was clicked
        """
        return st.button(
            "🚀 Process Video", 
            type="primary", 
            use_container_width=True
        )
    
    @staticmethod
    def render_question_input() -> str:
        """
        Render question input field.
        
        Returns:
            User's question text
        """
        return st.text_input(
            "💬 Ask a question about the video:",
            placeholder="e.g., What happens at the beginning?"
        )
    
    @staticmethod
    def render_search_button() -> bool:
        """
        Render search button.
        
        Returns:
            True if button was clicked
        """
        return st.button("🔍 Search", type="primary")
    
    @staticmethod
    def render_answer(answer: str):
        """
        Render the generated answer.
        
        Args:
            answer: Answer text from LLM
        """
        st.markdown("### 💡 Answer")
        st.markdown(answer)
        st.divider()
    
    @staticmethod
    def render_search_results(search_results: List[SearchResult]):
        """
        Render search results with keyframes.
        
        Args:
            search_results: List of SearchResult objects
        """
        if not search_results:
            return
            
        st.markdown("### 🎬 Relevant Video Segments")
        
        for idx, result in enumerate(search_results):
            segment = result.segment
            
            with st.expander(
                f"📍 {format_timestamp(segment.start)} - {format_timestamp(segment.end)} "
                f"(Relevance: {result.score:.2%})",
                expanded=(idx == 0)
            ):
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    # Show keyframe
                    if segment.keyframe_path and os.path.exists(segment.keyframe_path):
                        st.image(segment.keyframe_path, use_container_width=True)
                    else:
                        st.info("No keyframe available")
                
                with col2:
                    st.markdown("**Transcript:**")
                    st.write(segment.text)
                    
                    # Jump to timestamp
                    st.markdown(f"⏱️ **Jump to: {format_timestamp(segment.start)}**")
                    st.caption("(Use the video player above to navigate)")
    
    @staticmethod
    def show_success_message():
        """Show success message with balloons."""
        st.success("Video processed successfully! Go to 'Ask Questions' tab.")
        st.balloons()
    
    @staticmethod
    def show_warning(message: str):
        """Show warning message."""
        st.warning(f"⚠️ {message}")
    
    @staticmethod
    def show_no_results_warning():
        """Show no results warning."""
        st.warning("No relevant segments found. Try a different question.")
