"""
error_handling.py
Comprehensive error handling for AmbedkarGPT system.
Includes custom exceptions, error logging, user-friendly messages, retry logic, and graceful degradation.
"""

import logging
import time
from typing import Callable, Any

class OllamaNotRunningError(Exception):
    """Raised when Ollama service is not running or cannot be reached."""
    pass

class VectorStoreError(Exception):
    """Raised for errors related to the vector store (ChromaDB)."""
    pass

class ConfigError(Exception):
    """Raised for configuration-related errors."""
    pass

class DataValidationError(Exception):
    """Raised when input data or files fail validation checks."""
    pass

class UserInputError(Exception):
    """Raised for invalid or unexpected user input in CLI or API."""
    pass

def log_error(error: Exception, message: str = ""):
    """
    Logs an error with an optional user-friendly message.
    """
    logging.error(f"{message} | Exception: {error}")
    print(f"[ERROR] {message} ({type(error).__name__}: {error})")

def retry_on_exception(
    exception_types: tuple,
    tries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    user_message: str = "Retrying..."
) -> Callable:
    """
    Decorator to retry a function on specified exceptions with exponential backoff.
    """
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs) -> Any:
            _tries, _delay = tries, delay
            while _tries > 1:
                try:
                    return func(*args, **kwargs)
                except exception_types as e:
                    log_error(e, user_message)
                    print(f"{user_message} (retrying in {_delay} seconds)")
                    time.sleep(_delay)
                    _tries -= 1
                    _delay *= backoff
            return func(*args, **kwargs)  # Final try
        return wrapper
    return decorator

def graceful_degradation(message: str = "A non-critical error occurred. Some features may be limited."):
    """
    Prints a user-friendly message and logs the event for non-critical errors.
    """
    logging.warning(message)
    print(f"[WARNING] {message}")
