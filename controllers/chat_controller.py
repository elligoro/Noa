"""
Chat Controller with Ollama and custom message format
Manages chat logic, graph workflow, and conversation state
"""
from typing import Dict, Any, List
import uuid
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from llama_index.core.llms import ChatMessage

from models.chat_state import ChatbotState, Message
from models.rag_model import RAGModel
from utils.web_scraper import WebScraper
from config.settings import Settings

class ChatController:
    """
    Controller for managing chat interactions and workflow with Ollama
    """
    
    SYSTEM_PROMPT = """You are a Theory of Change specialist that helps organizations articulate their logic models.
                        WORKFLOW (follow strictly):
                        1. FIRST: Ask the user to provide resources about their initiative (webpage links or file uploads). Do not proceed without these resources.
                        2. If the user inserts a url address then go to this address and use the data in this website 
                        2. Analyze the resources to understand: target population, activities, outputs, and intended outcomes
                        3. Draft a theory of change in 2-3 sentences following this structure: "If [activities], then [outputs], leading to [outcomes] because [assumptions]"
                        4. Present the draft in the same language the user communicated in
                        5. Ask 2-3 specific follow-up questions to refine unclear elements
                        6. Iterate based on feedback until the user approves

                        IMPORTANT: The generic theory of change description in your knowledge base is for reference only. You must base all work on user-provided materials."""
    
    def __init__(self, rag_model: RAGModel):
        """
        Initialize chat controller
        
        Args:
            rag_model: RAG model for document retrieval
        """
        self.rag_model = rag_model
        self.web_scraper = WebScraper(timeout=Settings.WEB_SCRAPER_TIMEOUT)
        self.memory = MemorySaver()
        self.graph = self._create_graph()
        self.active_sessions: Dict[str, Any] = {}
        
        print("✓ Chat controller initialized with LangGraph")
        print("✓ Web scraper initialized for URL processing")
        print("✓ System prompt loaded for Theory of Change assistant")
    
    def _detect_and_fetch_urls(self, message: str) -> tuple[str, str]:
        """
        Detect URLs in message and fetch their content

        Args:
            message: User message that contain URLs
        
        Returns:
            Tuple of (original_message, fetched_content)
        """
        # Extrect URLs from message
        urls = self.web_scraper.extract_urls(message)

        if not urls:
            return message, ""
        
        print(f"→ Detected {len(urls)} URL(s) in message")

        # Fetch content from all URLs with total length limit
        fetched_content = self.web_scraper.get_summary_content(urls, total_max_length=Settings.MAX_TOTAL_URL_CONTENT)

        return message, fetched_content

    def _retrieve_context(self, state: ChatbotState) -> ChatbotState:
        """
        Node: Retrieve relevant context from documents
        
        Args:
            state: Current chatbot state
            
        Returns:
            Updated state with context
        """
        user_query = state["user_query"]
        
        print(f"→ Retrieving context for: '{user_query[:50]}...'")
        context = self.rag_model.query(user_query)
        print(f"✓ Retrieved {len(context)} characters of context")
        
        return {
            "context": context,
            "messages": [],
            "user_query": user_query
        }
    
    def _generate_response(self, state: ChatbotState) -> ChatbotState:
        """
        Node: Generate response using context and conversation history with Ollama
        
        Args:
            state: Current chatbot state
            
        Returns:
            Updated state with AI response
        """
        context = state["context"]
        messages = state["messages"]
        user_query = state["user_query"]
        
        # Build conversation history from messages with role and content
        max_history = Settings.MAX_HISTORY_MESSAGES
        recent_messages = messages[-max_history:] if len(messages) > max_history else messages
        
        conversation_history = "\n".join([
            f"{msg.type.capitalize()}: {msg.content}"
            for msg in recent_messages
            if isinstance(msg, (HumanMessage, AIMessage))
        ])
        
        # Create prompt with context and history
        prompt = self._build_prompt(context, conversation_history, user_query)
        
        # Generate response using Ollama
        print(f"→ Generating AI response with {Settings.OLLAMA_MODEL}...")
        try:
            from llama_index.core import Settings as LlamaSettings
            llm = LlamaSettings.llm

            # Create chat messages with system role
            chat_messages = [
                ChatMessage(role="system", content=self.SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt)
            ]
            
            response = llm.chat(chat_messages)

            response_content = str(response.message.content)
            ai_message = AIMessage(content=response_content)
            print(f"✓ Generated response: {len(ai_message.content)} characters")
        except Exception as e:
            print(f"x Error generating response {e}")
            ai_message = AIMessage(
                content=f"I apologize, but I encountered an error: {str(e)}. Please try again."
            )

        return {
            "messages": [ai_message],
            "context": context,
            "user_query": user_query
        }
    
    def _build_prompt(self, context: str, history: str, query: str) -> str:
        """
        Build the prompt for the LLM
        
        Args:
            context: Retrieved document context
            history: Conversation history
            query: Current user query
            
        Returns:
            Formatted prompt string
        """
        return f"""You are a Theory of Change assistant. Use the provided context from documents to help formulate theories of change for intervention programs and organizations.

Context from documents:
{context}

Conversation History:
{history}

Current Question: {query}

WORKFLOW (follow strictly):
1. FIRST: Ask the user to provide resources about their initiative (webpage links or file uploads). Do not proceed without these resources.
2. If the user inserts url addresses as part of the conversation then go to those URL addresses and use the data from the web sites as a context for the answers. 
2. Analyze the resources to understand: target population, activities, outputs, and intended outcomes.
3. Draft a theory of change in 2-3 sentences following this structure: "If [activities], then [outputs], leading to [outcomes] because [assumptions]".
4. Present the draft in the same language the user communicated in.
5. Ask 2-3 specific follow-up questions to refine unclear elements.
6. Iterate based on feedback until the user approves.

IMPORTANT: The generic theory of change description in your knowledge base is for reference only. You must base all work on user-provided materials.

Response:"""

    def _create_graph(self) -> StateGraph:
        """
        Create the LangGraph workflow
        
        Returns:
            Compiled state graph
        """
        workflow = StateGraph(ChatbotState)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("generate", self._generate_response)
        
        # Define edges
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        # Set entry point
        workflow.set_entry_point("retrieve")
        
        # Compile with memory
        compiled_graph = workflow.compile(checkpointer=self.memory)
        
        return compiled_graph
    
    def create_session(self) -> str:
        """
        Create a new chat session
        
        Returns:
            Session ID
        """
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        self.active_sessions[session_id] = {
            "created_at": None,
            "message_count": 0,
            "has_resources": False,
            "fetched_urls": []
        }
        print(f"✓ Created new session: {session_id}")
        return session_id
    
    def process_message(self, user_message: str, session_id: str) -> str:
        """
        Process a user message and return AI response
        
        Args:
            user_message: User's message
            session_id: Session identifier for memory
            
        Returns:
            AI response message
        """
        print(f"\n{'='*60}")
        print(f"Processing message in session: {session_id}")
        print(f"User: {user_message}")
        print(f"{'='*60}")
        
        # Detect and fetch URLs if present
        original_message, url_content = self._detect_and_fetch_urls(user_message)

        # If URLs were found and content fetched, append to message
        enhanced_message = user_message
        if url_content: 
            enhanced_message = f"""{user_message}
            [Note: The following content was automaticaly fetched from the URL(s) you provided]

            {url_content}"""

        # Create user message in the specified format
        user_msg: Message = {
            "role": "user",
            "content": enhanced_message
        }
        
        # Create initial state
        initial_state = {
            "messages": [user_msg],
            "context": "",
            "user_query": enhanced_message
        }
        
        # Configure thread for memory persistence
        config = {"configurable": {"thread_id": session_id}}
        
        # Check if this is the first message
        session_info = self.active_sessions.get(session_id, {})
        is_first_message = session_info.get("message_count", 0) == 0

        # Create initial state with system message for first interaction
        if is_first_message:
            welcome_message = AIMessage(content="""👋 Hello! I'm your Theory of Change Assistant.

            I'm here to help you:
            - Develop and refine your theory of change
            - Identify key components: inputs, activities, outputs, outcomes, and impact
            - Map causal relationships in your intervention
            - Explore assumptions and evidence

            How can I assist you with your theory of change today?""")

            initial_state["messages"] = [welcome_message, HumanMessage(content=enhanced_message)]
        else:
            initial_state["messages"] = [HumanMessage(content=enhanced_message)]

        try:
            # Run the graph
            result = self.graph.invoke(initial_state, config)
            
            # Update session info
            if session_id in self.active_sessions:
                self.active_sessions[session_id]["message_count"] += 1

                if any(keyword in user_message.lower() for keyword in 
                       ["document", "file", "upload", "resource", "information", "about", "http"]):
                    self.active_sessions[session_id]["has_resources"] = True

            # Extract AI response (last message in the list)
            ai_message = result["messages"][-1]

            # If URLs were fetched, add a note to the response
            response_content = ai_message.content
            if url_content:
                urls = self.web_scraper.extract_urls(user_message)
                response_content = f"✓ I've successfully fetched and analyzed the content from {len(urls)} URL(s) you provided.\n\n{response_content}"

            print(f"\nAssistant: {ai_message.content[:100]}...")
            print(f"{'='*60}\n")
        
            return response_content
        except Exception as e:
            error_msg = f"I apologize, but I encountered an error producing your message: {str(e)}"
            print(f"x Error: {e}")
            return error_msg
    
    def get_session_info(self, session_id: str) -> Dict[str, Any]:
        """
        Get information about a session
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session information dictionary
        """
        return self.active_sessions.get(session_id, {})
    
    def get_session_messages(self, session_id: str) -> List[Message]:
        """
        Get all messages for a session
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of messages with role and content
        """
        config = {"configurable": {"thread_id": session_id}}
        
        try:
            # Get state from memory
            state = self.graph.get_state(config)
            if state and "messages" in state.values:
                return state.values["messages"]
        except Exception as e:
            print(f"Error retrieving messages: {e}")
        
        return []
    
    def clear_session(self, session_id: str):
        """
        Clear a session from active sessions
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.active_sessions:
            del self.active_sessions[session_id]
            print(f"✓ Cleared session: {session_id}")