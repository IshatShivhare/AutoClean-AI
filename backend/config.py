# Optional config for API keys and settings
"""
Configuration file for the CoralX application.

This file defines a Config class that holds configuration variables, such as
secret keys and API keys. It retrieves these values from environment variables,
providing default values for development purposes.
"""
import os

class Config:
    """
    Configuration class for the Flask application.
    
    Attributes:
        SECRET_KEY (str): A secret key for session management and other security purposes.
                          It's recommended to set this as an environment variable.
        OPENAI_API_KEY (str): The API key for OpenAI services, used by the AI agent.
                              This should be set as an environment variable.
    """
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev')
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
