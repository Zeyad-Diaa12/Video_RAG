"""
Vector database manager using Qdrant.
"""
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import streamlit as st

from ..models import VideoSegment, SearchResult
from ..config import VECTOR_SIZE, COLLECTION_NAME


class VectorDatabase:
    """Manages vector database operations with Qdrant."""
    
    def __init__(self):
        self._client = None
    
    @property
    def client(self) -> QdrantClient:
        """Lazy load Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(":memory:")
        return self._client
    
    def create_collection(self, collection_name: str) -> bool:
        """
        Create a new collection in Qdrant (recreates if exists, clearing old data).

        """
        try:
            st.info(f"Creating/recreating collection '{collection_name}' (vector size: {VECTOR_SIZE})")
            self.client.recreate_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE, 
                    distance=Distance.COSINE
                )
            )
            st.success(f"Collection '{collection_name}' created successfully")
            return True
        except Exception as e:
            st.error(f"Error creating collection: {e}")
            import traceback
            st.error(traceback.format_exc())
            return False
    
    def insert_segments(
        self, 
        collection_name: str, 
        segments: List[VideoSegment], 
        embeddings: List[List[float]]
    ) -> bool:
        """
        Insert segments with embeddings into the collection.
        
        """
        try:
            if len(segments) != len(embeddings):
                st.error(f"Mismatch: {len(segments)} segments but {len(embeddings)} embeddings")
                return False
            
            points = []
            for idx, (segment, embedding) in enumerate(zip(segments, embeddings)):
                points.append(
                    PointStruct(
                        id=idx,
                        vector=embedding,
                        payload={
                            'text': segment.text,
                            'start': segment.start,
                            'end': segment.end,
                            'keyframe_path': segment.keyframe_path
                        }
                    )
                )
            
            st.info(f"Upserting {len(points)} points to collection '{collection_name}'")
            self.client.upsert(
                collection_name=collection_name, 
                points=points
            )
            st.success(f"Successfully upserted {len(points)} points")
            return True
        except Exception as e:
            st.error(f"Error inserting segments: {e}")
            import traceback
            st.error(traceback.format_exc())
            return False
    
    def search(
        self, 
        collection_name: str, 
        query_vector: List[float], 
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        Search for similar segments using vector similarity.
        
        """
        try:
            results = self.client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=top_k
            )
            
            search_results = []
            for result in results:
                segment = VideoSegment(
                    text=result.payload['text'],
                    start=result.payload['start'],
                    end=result.payload['end'],
                    keyframe_path=result.payload['keyframe_path']
                )
                search_results.append(SearchResult(segment=segment, score=result.score))
            
            return search_results
        except Exception as e:
            st.error(f"Error searching segments: {e}")
            return []
    
    def collection_exists(self, collection_name: str) -> bool:
        """
        Check if a collection exists.

        """
        try:
            collections = self.client.get_collections().collections
            return any(col.name == collection_name for col in collections)
        except Exception as e:
            return False
    
    def get_collection_count(self, collection_name: str) -> int:
        """
        Get the number of points in a collection.
        
        """
        try:
            collection_info = self.client.get_collection(collection_name)
            return collection_info.points_count
        except Exception as e:
            st.error(f"Error getting collection count: {e}")
            return 0
