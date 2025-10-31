"""
Data models for the Video RAG application.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class VideoSegment:
    """Represents a video transcript segment with metadata."""
    start: float
    end: float
    text: str
    keyframe_path: Optional[str] = None
    
    @property
    def duration(self) -> float:
        """Get the duration of the segment in seconds."""
        return self.end - self.start
    
    @property
    def mid_timestamp(self) -> float:
        """Get the middle timestamp of the segment."""
        return (self.start + self.end) / 2


@dataclass
class SearchResult:
    """Represents a search result with relevance score."""
    segment: VideoSegment
    score: float
    
    def to_dict(self):
        """Convert to dictionary for payload storage."""
        return {
            'text': self.segment.text,
            'start': self.segment.start,
            'end': self.segment.end,
            'keyframe_path': self.segment.keyframe_path,
            'score': self.score
        }
