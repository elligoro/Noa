"""
Chat state definitions for LangGraph with custom message format
"""
from typing import TypedDict, Annotated, List, Dict
import operator

class Message(TypedDict):
    """
    Message format with role and content
    
    Attributes:
        role: The role of the message sender ('user' or 'assistant')
        content: The message content
    """
    role: str
    content: str

class ChatbotState(TypedDict):
    """
    State schema for the chatbot conversation.
    
    Attributes:
        messages: List of messages with role and content
        context: Retrieved context from documents
        user_query: Current user query
    """
    messages: Annotated[List[Message], operator.add]
    context: str
    user_query: str