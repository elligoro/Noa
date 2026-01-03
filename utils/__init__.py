"""
Utilities package
"""
from .message_utils import (
    format_message,
    messages_to_string,
    get_messages_by_role,
    get_last_message,
    messages_to_json
)

from .web_scraper import WebScraper

__all__ = [
    'format_message',
    'messages_to_string',
    'get_messages_by_role',
    'get_last_message',
    'messages_to_json',
    'WebScraper'
]