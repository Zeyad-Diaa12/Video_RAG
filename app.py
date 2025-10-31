"""
Main Streamlit application for Video RAG Assistant.
"""
import streamlit as st

from src.config import PAGE_TITLE, PAGE_ICON, TOP_K_RESULTS
from src.services import VideoPipeline, LLMInterface
from src.ui import VideoRAGUI


@st.cache_resource
def get_pipeline():
    """Get or create a cached pipeline instance."""
    return VideoPipeline()

@st.cache_resource
def get_llm():
    """Get or create a cached LLM interface."""
    return LLMInterface()


class VideoRAGApp:
    """Main application class for Video RAG Assistant."""
    
    def __init__(self):
        self._configure_page()
        self._initialize_session_state()
        self.pipeline = get_pipeline()
        self.llm = get_llm()
        self.ui = VideoRAGUI()
    
    @staticmethod
    def _configure_page():
        """Configure Streamlit page settings."""
        st.set_page_config(
            page_title=PAGE_TITLE,
            page_icon=PAGE_ICON,
            layout="wide"
        )
    
    @staticmethod
    def _initialize_session_state():
        """Initialize session state variables."""
        if 'video_processed' not in st.session_state:
            st.session_state.video_processed = False
        if 'segments' not in st.session_state:
            st.session_state.segments = []
        if 'video_path' not in st.session_state:
            st.session_state.video_path = None
    
    def _handle_video_upload(self):
        """Handle video upload and processing."""
        uploaded_file = self.ui.render_upload_tab()
        
        if uploaded_file is not None:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                self.ui.render_video_player(uploaded_file)
            
            with col2:
                if self.ui.render_process_button():
                    with st.spinner("Processing video..."):
                        success, video_path, segments = self.pipeline.process_video(
                            uploaded_file
                        )
                    
                    if success:
                        st.session_state.video_processed = True
                        st.session_state.video_path = video_path
                        st.session_state.segments = segments
                        self.ui.show_success_message()
    
    def _handle_questions(self):
        """Handle question answering interface."""
        st.header("Ask Questions About Your Video")
        
        if not st.session_state.video_processed:
            self.ui.show_warning("Please upload and process a video first!")
            return
        
        # Show video player
        if st.session_state.video_path:
            self.ui.render_video_player(st.session_state.video_path)
        
        # Question input
        question = self.ui.render_question_input()
        
        if self.ui.render_search_button() and question:
            with st.spinner("Searching and generating answer..."):
                # Search for relevant segments
                search_results = self.pipeline.search_and_answer(
                    question, 
                    top_k=TOP_K_RESULTS
                )
                
                if search_results and len(search_results) > 0:
                    # Generate answer using LLM
                    answer = self.llm.generate_answer(question, search_results)
                    
                    # Display results
                    if answer:
                        self.ui.render_answer(answer)
                    self.ui.render_search_results(search_results)
                else:
                    self.ui.show_no_results_warning()
    
    def run(self):
        """Run the main application."""
        st.title(f"{PAGE_ICON} Video RAG Assistant")
        st.markdown(
            "Upload a video, ask questions, and get answers with timestamps and keyframes!"
        )
        
        # Render sidebar
        self.ui.render_sidebar(
            st.session_state.video_processed, 
            st.session_state.segments
        )
        
        # Main content tabs
        tab1, tab2 = st.tabs(["📹 Upload Video", "❓ Ask Questions"])
        
        with tab1:
            self._handle_video_upload()
        
        with tab2:
            self._handle_questions()


def main():
    app = VideoRAGApp()
    app.run()


if __name__ == "__main__":
    main()
