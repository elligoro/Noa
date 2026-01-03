"""
Web Scraper Utility
Fetches and process content from URLs
"""
import requests
from bs4 import BeautifulSoup
import html2text
import validators
from typing import Optional, Dict
import re 

class WebScraper:
    """
    Utility class for scraping web content
    """

    def __init__(self, timeout: int = 30, max_content_length: int = 10000):
        """
        Initialize web scraper

        Args: 
            timeout: Request timeout in seconds
            max_content_length: Maximum character number for extracted content per URL
        """

        self.timeout = timeout
        self.max_content_length = max_content_length
        self.html_converter = html2text.HTML2Text()
        self.html_converter.ignore_links = False
        self.html_converter.ignore_images = True
        self.html_converter.ignore_emphasis = False

        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

    @staticmethod
    def extract_urls(text:str) -> list:
        """
        Extract urls from input text

        Args:
            text: Input text that may contain URLs

        Returns: 
            List of valid URLs found in the text
        """
        # Url patterm
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)

        # Validate URLs
        valid_urls = [url for url in urls if validators.url(url)]

        return valid_urls

    def fetch_url_content(self, url: str) -> Dict[str, str]:
        """
        Fetch and extract content from a URL

        Args:
            url: URL to fetch

        Returns:
            Dictionary with title, text content, and status
        """

        # Initial result state
        result = {
            "url": url,
            "success": False,
            "title": "",
            "content": "",
            "content_length": 0,
            "truncated": False,
            "error": None
        }

        try:
            print(f"-> Fetching content from: {url}")

            # Make a request
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            # Check if the HTTP response was successful 
            response.raise_for_status()
            # Parse HTML
            soup = BeautifulSoup(response.content, "html.parser")

            # Extract title
            title = soup.find("title")
            if title:
                result["title"] = title.get_text().strip()

            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()

            # Get text content
            # Try to find main content area first
            main_content = (
                soup.find("man") or
                soup.find("article") or
                soup.find("div", class_=re.compile(r"content|main|article", re.I)) or
                soup.find("div", id=re.compile(r"content|main|article", re.I))
                )
            if main_content:
                html_content = str(main_content)
            else:
                html_content = str(soup.body) if soup.body else str(soup)

            # Convert HTML to markdown-like text
            text_content = self.html_converter.handle(html_content)

            # Clean up the text
            text_content = self._clean_text(text_content)

            # Store original length
            original_length = len(text_content)
            result["content_length"] = original_length

            # Truncate if necessary
            if len(text_content) > self.max_content_length:
                text_content = self._smart_truncate(text_content, self.max_content_length)

            result["content"] = text_content
            result["success"] = True

            print(f"✓ Successfully fetched {len(text_content)} characters from {url}")
            print(f"Title: {result["title"]}")
        
        except requests.exceptions.Timeout:
            result["error"] = f"Request timeout after {self.timeout} seconds"
            print(f"x Timeout fetching {url}")
        
        except requests.exceptions.RequestException as e:
            result["error"] = f"Request failed: {str(e)}"
            print(f"x Error fetching {url}: {e}")
        
        except Exception as e:
            result["error"] = f"Unexpected error: {str(e)}"
            print(f"x Unexpected error fetching {url}: {e}")

        return result
    
    def _smart_truncate(self, text: str, max_length: int) -> str:
        """
        Intelligently truncate text to stay with max_length
        Tries to keep complete sentences and paragraphs

        Args:
            text: Text to truncate
            max_length: Maximum length
        Returns:
            Truncated text
        """
        if len(text) <= max_length:
            return text
        
        # Try to trancate at paragraph boundry
        truncated = text[:max_length]

        # Find last paragraph break
        last_paragraph = truncated.rfind("\n\n")
        if last_paragraph > max_length * 0.7:
            truncated = truncated[:last_paragraph]
        else:
            # Find last sentence break
            last_sentence = max(
                truncated.rfind(". "),
                truncated.rfind("! "),
                truncated.rfind("? ")
            )
            if last_sentence > max_length * 0.8:
                truncated  = truncated[:last_sentence + 1]
        return truncated.strip() + "\n\n[Content truncated...]"

    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text

        Args:
            text: Raw text content

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
        # Remove excessive spaces
        text = re.sub(r" +", " ", text)

        # Trim lines
        lines = [line.strip() for line in text.split("\n")]
        cleaned_lines = []
        for line in lines:
            line = line.strip()

            # Keep lines that are either empty (paragraph breaks) or have substantial content
            if not line or len(line) > 20 or line.endswith(":"):
                cleaned_lines.append(line)

        text = "\n".join(lines)

        # Final cleanup
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

        return text.strip()
    
    def fetch_multiple_urls(self, urls: list) -> Dict[str, Dict]:
        """
        Fecth content from multiple URLs

        Args:
            urls: List of URLs to fetch

        Returns:
            Dictionary mapping URLs to their content 
        """

        results = {}
        for url in urls:
            results[url] = self.fetch_url_content(url)

    def get_summary_content(self, urls: list, total_max_length: int = 15000) -> str:
        """
        Fetch and combine content from multiple URLs with total length limit

        Args:
            urls: List of URLs to fetch
            total_max_length: Maximum total length for all URLs combined
        Returns:
            Combined content from all URLs
        """
        if not urls:
            return ""
        
        # Calculate max length per URL
        max_per_url = total_max_length // len(urls)

        # Temporarily adjust max_content_length
        original_max = self.max_content_length
        self.max_content_length = max_per_url

        try:
            results = self.fetch_multiple_urls(urls)
            if not results:
                return ""
            content_parts = []
            for url, result in results.items():
                if result["success"]:
                    truncated_note = " (truncated)" if result["truncated"] else ""
                    content_section = f"""--- Content from {url}{truncated_note} ---
                    Title: {result["title"]}

                    {result["content"]}
                    ---"""
                    content_parts.append(content_section)
                else:
                    content_parts.append(f"[Error fetching {url}: {result["error"]}]")
            return "\n\n".join(content_parts)
        finally:
            # Restore original max_content_length
            self.max_content_length = original_max
