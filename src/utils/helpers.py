"""
Utility functions for the Video RAG application.
"""
from datetime import timedelta
from typing import Callable, Any
import streamlit as st


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds to HH:MM:SS format.

    """
    return str(timedelta(seconds=int(seconds)))


def with_progress(func: Callable, message: str) -> Any:
    """
    Execute a function with a spinner progress indicator.

    """
    with st.spinner(message):
        return func()


def safe_execute(func: Callable, error_message: str, default_return=None) -> Any:
    """
    Safely execute a function with error handling.

    """
    try:
        return func()
    except Exception as e:
        st.error(f"{error_message}: {e}")
        return default_return
