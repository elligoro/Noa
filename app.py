"""
RAG Chatbot Application with Ollama
Main entry point following MVC architecture
"""
import sys
import json
from config.settings import Settings
from models.rag_model import RAGModel
from controllers.chat_controller import ChatController
from views.gradio_view import GradioView

def check_documents():
    """Check if documents directory exists and has files"""
    import os
    
    if not os.path.exists(Settings.DOCUMENTS_PATH):
        print(f"\n⚠️  Documents directory not found: {Settings.DOCUMENTS_PATH}")
        print("Creating directory...")
        os.makedirs(Settings.DOCUMENTS_PATH)
        print(f"✓ Created directory: {Settings.DOCUMENTS_PATH}")
        print("\n📝 Please add your document files to this folder and restart the application.\n")
        return False
    
    files = [
        f for f in os.listdir(Settings.DOCUMENTS_PATH)
        if os.path.isfile(os.path.join(Settings.DOCUMENTS_PATH, f))
        and not f.startswith('.')
    ]
    
    if len(files) == 0:
        print(f"\n⚠️  No documents found in: {Settings.DOCUMENTS_PATH}")
        print("\n📝 Please add your document files (txt, pdf, docx, md, etc.) to this folder and restart.\n")
        return False
    
    print(f"✓ Found {len(files)} document(s) in {Settings.DOCUMENTS_PATH}")
    for i, file in enumerate(files, 1):
        print(f"  {i}. {file}")
    return True

def demonstrate_message_format(chat_controller):
    """Show the expected message format"""
    try:
        # For LangGraph with InMemorySaver, we need to get the state
        # Assuming you have a thread_id stored in the controller
        config = {"configurable": {"thread_id": chat_controller.thread_id}}
        
        # Get the current state
        state = chat_controller.graph.get_state(config)
        
        # Extract messages from state
        messages = state.values.get("messages", [])
        
        # Convert to simple dict format
        simple_messages = [
            {
                "role": msg.type if hasattr(msg, 'type') else msg.__class__.__name__.replace('Message', '').lower(),
                "content": msg.content
            }
            for msg in messages
        ]
        
        print(json.dumps(simple_messages, indent=2))
        
    except Exception as e:
        print(f"⚠️ Error displaying messages: {e}")

def main():
    """Main application entry point"""
    
    print("="*60)
    print("🤖 RAG CHATBOT WITH OLLAMA (LOCAL LLM)")
    print("   Messages Format: [{'role': str, 'content': str}]")
    print("="*60)
    print()
    
    try:
        # Validate settings
        print("📋 Validating configuration...")
        Settings.validate()
        print("✓ Configuration validated")
        print()
        
        # Check Ollama connection
        print("🔌 Checking Ollama connection...")
        if not Settings.check_ollama_connection():
            print("\n❌ Cannot proceed without Ollama. Please start Ollama and try again.")
            print("\nQuick start guide:")
            print("  1. Install Ollama: https://ollama.ai")
            print("  2. Start Ollama: ollama serve")
            print(f"  3. Pull LLM model: ollama pull {Settings.OLLAMA_MODEL}")
            print(f"  4. Pull embedding model: ollama pull {Settings.OLLAMA_EMBEDDING_MODEL}")
            sys.exit(1)
        print()
        
        # Check Ollama models
        print("🔍 Checking Ollama models...")
        if not Settings.check_ollama_models():
            print("\n❌ Required models not found. Please pull them and try again.")
            sys.exit(1)
        print()
        
        # Check documents
        print("📁 Checking documents...")
        if not check_documents():
            sys.exit(1)
        print()
        
        # Initialize Model
        print("🔧 Initializing RAG Model with Ollama...")
        print("(Creating embeddings may take a few moments...)")
        rag_model = RAGModel(Settings.DOCUMENTS_PATH)
        print()
        
        # Initialize Controller
        print("🎮 Initializing Chat Controller...")
        chat_controller = ChatController(rag_model)
        print()
        
        # Demonstrate message format
        demonstrate_message_format(chat_controller)
        
        # Initialize View
        print("🖥️  Initializing Gradio View...")
        gradio_view = GradioView(chat_controller)
        print()
        
        # Launch application
        print("="*60)
        print("✅ ALL COMPONENTS INITIALIZED SUCCESSFULLY")
        print("="*60)
        print()
        print(f"🏠 Running 100% locally with Ollama")
        print(f"📚 Loaded documents from: {Settings.DOCUMENTS_PATH}")
        print(f"🤖 Using model: {Settings.OLLAMA_MODEL}")
        print(f"🔢 Using embeddings: {Settings.OLLAMA_EMBEDDING_MODEL}")
        print(f"📝 Message format: {{'role': str, 'content': str}}")
        print()
        
        gradio_view.launch()
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please add documents to the documents folder and try again.\n")
        sys.exit(1)
    
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("Please check your .env file and try again.\n")
        sys.exit(1)
    
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()