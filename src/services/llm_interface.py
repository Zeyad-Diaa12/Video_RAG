"""
LLM interface for answer generation.
"""
from typing import List
import openai
import streamlit as st

from ..models import SearchResult
from ..utils.helpers import format_timestamp
from ..config import (
    OPENROUTER_API_KEY, 
    OPENROUTER_BASE_URL, 
    LLM_MODEL, 
    LLM_MAX_TOKENS, 
    LLM_TEMPERATURE
)


class LLMInterface:
    """Handles LLM interactions for answer generation."""
    
    def __init__(self):
        self.client = openai.OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY
        )
    
    def _build_context(self, search_results: List[SearchResult]) -> str:
        """
        Build context string from search results.
        
        """
        context_parts = []
        for result in search_results:
            segment = result.segment
            timestamp_str = (
                f"[{format_timestamp(segment.start)} - "
                f"{format_timestamp(segment.end)}]"
            )
            context_parts.append(f"{timestamp_str}: {segment.text}")
        
        return "\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build the prompt for the LLM.
        
        Args:
            query: User's question
            context: Context from retrieved segments
            
        Returns:
            Formatted prompt string
        """
        return f"""Based on the following video transcript segments, answer the user's question. 
Include specific timestamps in your answer when referencing parts of the video.

Context from video:
{context}

User question: {query}

Answer (include timestamps where relevant):"""
    
    def generate_answer(self, query: str, search_results: List[SearchResult]) -> str:
        """
        Generate answer using LLM with context from retrieved segments.
        
        Args:
            query: User's question
            search_results: List of SearchResult objects with context
            
        Returns:
            Generated answer text
        """
        try:
            context = self._build_context(search_results)
            prompt = self._build_prompt(query, context)
            
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {
                        "role": "system", 
                        "content": (
                            "You are a helpful video assistant. Answer questions about "
                            "videos based on the provided transcript segments. Always "
                            "include timestamps when referencing specific parts."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE
            )
            
            return response.choices[0].message.content
        except Exception as e:
            st.error(f"Error generating answer: {e}")
            return "Sorry, I couldn't generate an answer. Please try again."
