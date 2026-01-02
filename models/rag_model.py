"""
RAG (Retrieval-Augmented Generation) Model
Handles document loading, indexing, and querying
"""
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from config.settings import Settings as AppSettings

class RAGModel:
    """
    Model for document retrieval and question answering
    """
    
    def __init__(self, documents_path: str = None):
        """
        Initialize RAG model with documents
        
        Args:
            documents_path: Path to documents directory
        """
        self.documents_path = documents_path or AppSettings.DOCUMENTS_PATH
        self.index = None
        self.query_engine = None
        
        self._configure_llamaindex()
        self._load_documents()
    
    def _configure_llamaindex(self):
        """Configure LlamaIndex settings with Ollama"""
        print(f"Configuring Ollama LLM: {AppSettings.OLLAMA_MODEL}")
        print(f"Ollama Base URL: {AppSettings.OLLAMA_BASE_URL}")

        # Configure Ollama LLM
        Settings.llm = Ollama(
            model=AppSettings.OLLAMA_MODEL,
            base_url=AppSettings.OLLAMA_BASE_URL,
            temperature=AppSettings.TEMPERATURE,
            request_timeout=AppSettings.REQUEST_TIMEOUT,
        )

        # Configure Ollama Embeddings
        Settings.embed_model = OllamaEmbedding(
            model_name=AppSettings.OLLAMA_EMBEDDING_MODEL,
            base_url=AppSettings.OLLAMA_BASE_URL,
        )

        print(f"✓ Configured LLM: {AppSettings.OLLAMA_MODEL}")
        print(f"✓ Configured Embeddings: {AppSettings.OLLAMA_EMBEDDING_MODEL}")
    
    def _load_documents(self):
        """Load and index documents"""
        if not os.path.exists(self.documents_path):
            raise FileNotFoundError(
                f"Documents directory not found: {self.documents_path}"
            )
        
        files = [
            f for f in os.listdir(self.documents_path)
            if os.path.isfile(os.path.join(self.documents_path, f))
            and not f.startswith('.')
        ]
        
        if len(files) == 0:
            raise ValueError(
                f"No documents found in {self.documents_path}. "
                "Please add your documents and restart."
            )
        
        print(f"Loading documents from {self.documents_path}...")
        documents = SimpleDirectoryReader(self.documents_path).load_data()
        
        print(f"Creating vector index for {len(documents)} documents...")
        self.index = VectorStoreIndex.from_documents(documents)
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=AppSettings.SIMILARITY_TOP_K
        )
        
        print(f"✓ Successfully loaded and indexed {len(documents)} documents")
        print(f"✓ Document files: {', '.join(files)}")
    
    def query(self, question: str) -> str:
        """
        Query the documents for relevant information
        
        Args:
            question: User's question
            
        Returns:
            Relevant context from documents
        """
        if not self.query_engine:
            raise RuntimeError("Query engine not initialized")
        
        response = self.query_engine.query(question)
        return str(response)
    
    def get_document_count(self) -> int:
        """Get the number of loaded documents"""
        if self.index:
            return len(self.index.docstore.docs)
        return 0