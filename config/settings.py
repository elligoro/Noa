"""
Configuration settings for the RAG Chatbot application
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    """Application settings"""

    # Ollama Configuration
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
    OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

    # Documents configuration
    DOCUMENTS_PATH = os.getenv("DOCUMENTS_PATH","")

    # Server configurtion
    SERVER_PORT = int(os.getenv("SERVER_PORT","7860"))
    SERVER_NAME = os.getenv("SERVER_NAME","0.0.0.0")
    SHARE_GRADIO = os.getenv("SHARE_GRADIO","False").lower() == "true"

    # Model configuration
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
    SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "3"))
    REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120.0"))
    CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "4096"))

    # Chat configuration
    MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES","4"))

    # Theory of Change specific settings
    MAX_THEORY_SENTENCES = int(os.getenv("MAX_THEORY_SENTENCES", "3"))
    REQUIRE_RESOURCES_FIRST = os.getenv("REQUIRE_RESOURCES_FIRST", "True").lower() == "true"

    # Web scraper configuration
    WEB_SCRAPER_TIMEOUT = int(os.getenv("WEB_SCRAPER_TIMEOUT", "30"))
    MAX_URL_CONTENT_LENGTH = int(os.getenv("MAX_URL_CONTENT_LENGTH", "8000"))
    MAX_TOTAL_URL_CONTENT = int(os.getenv("MAX_TOTAL_URL_CONTENT", "12000"))

    # Context Management
    MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "2000"))

    @classmethod
    def validate(cls):
        """Validate required settings"""

        if not os.path.exists(cls.DOCUMENTS_PATH):
            os.makedirs(cls.DOCUMENTS_PATH)
            print(f"Created documents directory: {cls.DOCUMENTS_PATH}")

        return True

    @classmethod
    def check_ollama_connection(cls):
        """Check if Ollama is running and accessible"""
        try:
            import requests
            response = requests.get(f"{cls.OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                print(f"✓ Ollama is running at {cls.OLLAMA_BASE_URL}")
                return True
            else:
                print(f"⚠️  Ollama responded with status code: {response.status_code}")
                return False
        except requests.exceptions.ConnectionError:
            print(f"❌ Cannot connect to Ollama at {cls.OLLAMA_BASE_URL}")
            print("\nPlease ensure Ollama is running:")
            print("  1. Install Ollama from https://ollama.ai")
            print("  2. Run: ollama serve")
            print(f"  3. Pull model: ollama pull {cls.OLLAMA_MODEL}")
            print(f"  4. Pull embeddings: ollama pull {cls.OLLAMA_EMBEDDING_MODEL}")
            return False
        except Exception as e:
            print(f"❌ Error checking Ollama: {e}")
            return False
        
    @classmethod
    def check_ollama_models(cls):
        """Check if required Ollama models are available"""
        try:
            import requests
            response = requests.get(f"{cls.OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                available_models = [model["name"] for model in data.get("models", [])]

                llm_available = any(cls.OLLAMA_MODEL in model for model in available_models)
                embed_available = any(cls.OLLAMA_EMBEDDING_MODEL in model for model in available_models)

                if not llm_available:
                    print(f"⚠️  Model '{cls.OLLAMA_MODEL}' not found")
                    print(f"   Run: ollama pull {cls.OLLAMA_MODEL}")

                if not embed_available:
                    print(f"⚠️  Embedding model '{cls.OLLAMA_EMBEDDING_MODEL}' not found")
                    print(f"   Run: ollama pull {cls.OLLAMA_EMBEDDING_MODEL}")

                if llm_available and embed_available:
                    print("Both llm_available and embed_available models are available")
                    return True
            return False
        except Exception as e:
            print(f"❌ Error checking models: {e}")
            return False