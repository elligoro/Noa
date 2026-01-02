"""
Gradio View with Dictionary Format for Chat Messages
Handles the UI presentation and user interactions
"""
import gradio as gr
from typing import List, Dict, Tuple
from controllers.chat_controller import ChatController
from config.settings import Settings

class GradioView:
    """
    View class for Gradio UI
    """
    
    def __init__(self, controller: ChatController):
        """
        Initialize Gradio view
        
        Args:
            controller: Chat controller instance
        """
        self.controller = controller
        self.current_session_id = self.controller.create_session()
        self.demo = None

        print("✓ Gradio view initialized")
    
    def _handle_message(
        self, 
        message: str, 
        chat_history: List[Dict[str, str]]
    ) -> Tuple[str, List[Dict[str, str]]]:
        """
        Handle user message submission
        
        Args:
            message: User's message
            chat_history: Current chat history (list of dicts with role and content)
            
        Returns:
            Tuple of (empty string for input box, updated chat history)
        """
        if not message.strip():
            return "", chat_history
        
        try:
            # Initialize chat_history if None
            if chat_history is None:
                chat_history = []
            
            # Add user message to history
            chat_history.append({
                "role": "user",
                "content": message
            })
            
            # Get bot response from controller
            bot_response = self.controller.process_message(
                message, 
                self.current_session_id
            )
            
            # Add assistant response to history
            chat_history.append({
                "role": "assistant",
                "content": bot_response
            })
            
        except Exception as e:
            print(f"Error in _handle_message: {e}")
            import traceback
            traceback.print_exc()
            
            error_response = f"Sorry, an error occurred: {str(e)}"
            
            # Ensure user message is in history
            if not chat_history or chat_history[-1].get("role") != "user":
                chat_history.append({
                    "role": "user",
                    "content": message
                })
            
            # Add error response
            chat_history.append({
                "role": "assistant",
                "content": error_response
            })
        
        return "", chat_history
    
    def _clear_chat(self) -> Tuple[List, str]:
        """
        Clear chat history and create new session
        
        Returns:
            Tuple of (empty chat history, empty input box)
        """
        # Create new session
        self.current_session_id = self.controller.create_session()
        
        print("Chat cleared and new session created")
        return [], ""
    
    def _get_session_info(self) -> str:
        """
        Get current session information for display
        
        Returns:
            Formatted session info string
        """
        session_info = self.controller.get_session_info(self.current_session_id)
        doc_count = self.controller.rag_model.get_document_count()
        
        return f"""
### 📊 Session Info
**Session ID:** `{self.current_session_id[:16]}...`  
**Messages:** {session_info.get('message_count', 0)}  
**Documents:** {doc_count} loaded  
**Model:** {Settings.OLLAMA_MODEL} (Ollama)  
**Embeddings:** {Settings.OLLAMA_EMBEDDING_MODEL}
        """
    
    def create_interface(self) -> gr.Blocks:
        """
        Create and configure Gradio interface
        
        Returns:
            Configured Gradio Blocks interface
        """
        with gr.Blocks(
            title="Theory of Change Assistant",
            theme=gr.themes.Soft(),
            css="""
                .chat-container {max-width: 1200px; margin: auto;}
                .tips-box {background-color: #f0f0f0; padding: 15px; border-radius: 8px;}
                .gradio-container {font-family: 'Arial', sans-serif;}
                .header-box {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px;}
            """
        ) as demo:  # ⚠️ ADD "as demo" HERE
            
            # Header
            gr.Markdown(
                """
                # 🎯 Theory of Change Assistant
                ### Powered by LangGraph + LlamaIndex + Ollama + Gradio
                
                I help you formulate and refine your theory of change for intervention programs and organizations.
                
                **To get started:** Please provide information about your initiative by sharing documents or describing your program.
                """,
                elem_classes=["chat-container"]
            )
            
            with gr.Row():
                # Main chat column
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="💬 Conversation",
                        height=500,
                        show_label=False,
                        value=[
                        gr.ChatMessage(
                            role="assistant",  # No user message (shows only assistant message)
                            content="""This GPT receives information about an intervention program or organization and uses the information to formulate its theory of change in up to three sentences.
                        The GPT returns the theory of change in the language the user used.
                        It then asks follow-up questions and tweaks the theory of change based on the user's responses until the user is satisfied with the theory of change's phrasing.
                        Very important! Following the initial prompt, ask the user to provide resources about the initiative by directing them to a webpage or uploading files.
                        Do not begin forming the theory of change before receiving the resources.
                        The document found in the GPT's knowledge is a generic description of a theory of change and does not refer to a specific initiative.
                        The initiative details must be provided by the user."""
                        )
                    ]
                )

            with gr.Row():
                msg_input = gr.Textbox(
                    label="Your Message",
                    placeholder="Describe your initiative or ask about theory of change...",
                    scale=5,
                    show_label=False,
                    container=False
                )
                submit_btn = gr.Button(
                    "📤 Send",
                    variant="primary",
                    scale=1
                )
            
            with gr.Row():
                clear_btn = gr.Button(
                    "🗑️ New Session",
                    variant="secondary",
                    size="sm"
                )
            
            # Connect the events to your methods
            msg_input.submit(
                fn=self._handle_message,
                inputs=[msg_input, chatbot],
                outputs=[msg_input, chatbot]
            )
            
            submit_btn.click(
                fn=self._handle_message,
                inputs=[msg_input, chatbot],
                outputs=[msg_input, chatbot]
            )
            
            clear_btn.click(
                fn=self._clear_chat,
                outputs=[chatbot, msg_input]
            )
                    
        return demo

    def launch(self):
        """Launch the Gradio interface"""
        demo = self.create_interface()
        
        print(f"\n{'='*60}")
        print("🚀 Launching Gradio Interface...")
        print(f"   URL: http://{Settings.SERVER_NAME}:{Settings.SERVER_PORT}")
        print(f"{'='*60}\n")
        
        demo.launch(
            server_name=Settings.SERVER_NAME,
            server_port=Settings.SERVER_PORT,
            share=Settings.SHARE_GRADIO,
            show_error=True
        )