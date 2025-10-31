# Video RAG Assistant

A Streamlit application that enables intelligent question-answering over video content using Retrieval-Augmented Generation (RAG).

# Demo
https://github.com/user-attachments/assets/c0981383-5916-4f52-b9d3-9bddf3e2312b

## Quick Start

```bash
# Clone the repository
cd Video_RAG

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
copy .env.example .env
# Edit .env with your API key (already populated with default)

# Run the application
streamlit run app.py
```

## Features

- **Video Upload & Playback** - Upload MP4/AVI/MOV files and watch directly in the app
- **Audio Extraction** - FFmpeg-based audio extraction
- **Speech-to-Text** - Whisper transcription with timestamps
- **Keyframe Extraction** - OpenCV-based frame extraction at segment midpoints
- **Semantic Search** - Vector-based similarity search using embeddings
- **AI Question Answering** - LLM-generated answers with timestamps
- **Progress Tracking** - Visual feedback during 5-step processing
- **Index Status** - Sidebar showing segment count and details

## Installation

### Option 1: Using Conda (Recommended)

```bash
# Create a new conda environment
conda create -n video_rag python=3.11 -y

# Activate the environment
conda activate video_rag

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using Python venv

```bash
# Create virtual environment
python -m venv venv

# Activate the environment
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On Windows (CMD):
venv\Scripts\activate.bat
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Note:** Always activate your environment before running the application!

## Configuration

The application uses environment variables for configuration. Copy `.env.example` to `.env`:

```bash
copy .env.example .env  # Windows
cp .env.example .env    # Mac/Linux
```

Key configurations in `.env`:

```ini
# API Configuration
OPENROUTER_API_KEY=your-api-key-here

# Model Settings
WHISPER_MODEL=base              # Options: tiny, base, small, medium, large
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
LLM_MODEL=meta-llama/llama-3.2-3b-instruct:free

# Search Settings
TOP_K_RESULTS=5                 # Number of segments to retrieve
```

## Usage

1. **Start the Application**
   ```bash
   streamlit run app.py
   ```

2. **Upload Video**
   - Go to "Upload Video" tab
   - Select an MP4/AVI/MOV file
   - Click "Process Video"
   - Wait for 5-step processing (audio → transcription → keyframes → embeddings → indexing)

3. **Ask Questions**
   - Go to "Ask Questions" tab
   - Type your question in the text box
   - Click "Search"
   - View AI-generated answer with timestamps and keyframe thumbnails

### Technology Stack

- **Frontend**: Streamlit
- **Audio Processing**: FFmpeg, OpenAI Whisper
- **Video Processing**: OpenCV
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Database**: Qdrant (in-memory)
- **LLM**: OpenRouter API (Llama 3.2 3B Instruct)
