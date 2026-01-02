"""
Utility functions for message handling
"""
from typing import List, Dict
from models.chat_state import Message

def format_message(role: str, content: str) -> Message:
    """
    Create a message in the standard format
    
    Args:
        role: The role ('user' or 'assistant')
        content: The message content
        
    Returns:
        Formatted message dictionary
    """
    return {
        "role": role,
        "content": content
    }

def messages_to_string(messages: List[Message], max_messages: int = None) -> str:
    """
    Convert list of messages to formatted string
    
    Args:
        messages: List of messages
        max_messages: Maximum number of recent messages to include
        
    Returns:
        Formatted string representation
    """
    if max_messages:
        messages = messages[-max_messages:]
    
    return "\n".join([
        f"{msg.role}: {msg.content}"
        for msg in messages
    ])

def get_messages_by_role(messages: List[Message], role: str) -> List[Message]:
    """
    Filter messages by role
    
    Args:
        messages: List of messages
        role: Role to filter by ('user' or 'assistant')
        
    Returns:
        Filtered list of messages
    """
    return [msg for msg in messages if msg.role == role]

def get_last_message(messages: List[Message], role: str = None) -> Message:
    """
    Get the last message, optionally filtered by role
    
    Args:
        messages: List of messages
        role: Optional role to filter by
        
    Returns:
        Last message or None
    """
    if not messages:
        return None
    
    if role:
        filtered = get_messages_by_role(messages, role)
        return filtered[-1] if filtered else None
    
    return messages[-1]

def messages_to_json(messages: List[Message]) -> List[Dict[str, str]]:
    """
    Convert messages to JSON-serializable format
    
    Args:
        messages: List of messages
        
    Returns:
        List of message dictionaries
    """
    return [
        {"role": msg.role, "content": msg.content}
        for msg in messages
    ]