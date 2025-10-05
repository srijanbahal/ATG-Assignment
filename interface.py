"""
Interface Module

This module provides the command-line interface for the chatbot application,
handling user input, displaying responses, and managing the conversation loop.
"""

import sys
from typing import Optional
from model_loader import ModelLoader
from chat_memory import ChatMemory


class ChatbotInterface:
    """Handles the command-line interface for the chatbot."""
    
    def __init__(self, model_name: str = "distilgpt2", max_memory_turns: int = 5):
        """
        Initialize the chatbot interface.
        
        Args:
            model_name: Name of the Hugging Face model to use
            max_memory_turns: Maximum number of conversation turns to keep in memory
        """
        self.model_loader = ModelLoader(model_name)
        self.chat_memory = ChatMemory(max_memory_turns)
        self.running = False
        
    def initialize(self) -> bool:
        """
        Initialize the chatbot by loading the model.
        
        Returns:
            True if initialization successful, False otherwise
        """
        print("🤖 Initializing Chatbot...")
        print("=" * 50)
        
        success, message = self.model_loader.load_model()
        
        if success:
            print(f"✅ {message}")
            model_info = self.model_loader.get_model_info()
            print(f"📊 Model: {model_info.get('model_name', 'Unknown')}")
            print(f"💾 Parameters: {model_info.get('parameters', 0):,}")
            print(f"🖥️  Device: {model_info.get('device', 'Unknown')}")
            print("=" * 50)
            return True
        else:
            print(f"❌ {message}")
            return False
    
    def display_welcome_message(self) -> None:
        """Display welcome message and instructions."""
        print("\n🎉 Welcome to the Local Chatbot!")
        print("=" * 50)
        print("💬 Start chatting! Type your messages and press Enter.")
        print("📝 Commands:")
        print("   /exit    - Exit the chatbot")
        print("   /clear   - Clear conversation history")
        print("   /memory  - Show memory statistics")
        print("   /help    - Show this help message")
        print("=" * 50)
        print()
    
    def display_help(self) -> None:
        """Display help information."""
        print("\n📖 Chatbot Commands:")
        print("   /exit    - Exit the chatbot")
        print("   /clear   - Clear conversation history")
        print("   /memory  - Show memory statistics")
        print("   /help    - Show this help message")
        print("\n💡 Tips:")
        print("   • The chatbot remembers the last few exchanges")
        print("   • Type naturally - no special formatting needed")
        print("   • Use /clear if you want to start fresh")
        print()
    
    def display_memory_stats(self) -> None:
        """Display memory statistics."""
        stats = self.chat_memory.get_memory_stats()
        print(f"\n🧠 Memory Statistics:")
        print(f"   Max turns: {stats['max_turns']}")
        print(f"   Current turns: {stats['current_turns']}")
        print(f"   Messages in memory: {stats['messages_in_memory']}")
        print(f"   Memory full: {'Yes' if stats['memory_full'] else 'No'}")
        print()
    
    def process_command(self, user_input: str) -> bool:
        """
        Process special commands.
        
        Args:
            user_input: The user's input
            
        Returns:
            True if command was processed, False if input should be treated as normal message
        """
        command = user_input.lower().strip()
        
        if command == "/exit":
            return self.exit_chatbot()
        elif command == "/clear":
            self.chat_memory.clear_memory()
            print("🧹 Conversation history cleared!")
            return True
        elif command == "/memory":
            self.display_memory_stats()
            return True
        elif command == "/help":
            self.display_help()
            return True
        else:
            return False
    
    def exit_chatbot(self) -> bool:
        """
        Handle chatbot exit.
        
        Returns:
            True to indicate the chatbot should exit
        """
        print("\n👋 Exiting chatbot. Goodbye!")
        self.running = False
        return True
    
    def generate_bot_response(self, user_input: str) -> str:
        """
        Generate a bot response using the model and memory.
        
        Args:
            user_input: The user's input message
            
        Returns:
            The bot's response
        """
        try:
            # Add user message to memory
            self.chat_memory.add_user_message(user_input)
            
            # Generate full prompt with context
            full_prompt = self.chat_memory.get_full_prompt(user_input)
            
            # Generate response using the model
            print("🤔 Thinking...")
            response = self.model_loader.generate_response(full_prompt)
            
            # Add bot response to memory
            self.chat_memory.add_bot_response(response)
            
            return response
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            print(f"❌ {error_msg}")
            return "I'm sorry, I encountered an error. Please try again."
    
    def display_conversation_turn(self, user_input: str, bot_response: str) -> None:
        """
        Display a conversation turn in the terminal.
        
        Args:
            user_input: The user's message
            bot_response: The bot's response
        """
        print(f"\n👤 User: {user_input}")
        print(f"🤖 Bot: {bot_response}")
        print("-" * 50)
    
    def run(self) -> None:
        """Run the main chatbot loop."""
        if not self.initialize():
            print("❌ Failed to initialize chatbot. Exiting.")
            return
        
        self.display_welcome_message()
        self.running = True
        
        while self.running:
            try:
                # Get user input
                user_input = input("👤 You: ").strip()
                
                # Check if input is empty
                if not user_input:
                    continue
                
                # Process commands
                if self.process_command(user_input):
                    continue
                
                # Generate and display response
                bot_response = self.generate_bot_response(user_input)
                print(f"🤖 Bot: {bot_response}")
                print()
                
            except KeyboardInterrupt:
                print("\n\n⚠️  Interrupted by user.")
                self.exit_chatbot()
            except EOFError:
                print("\n\n⚠️  End of input detected.")
                self.exit_chatbot()
            except Exception as e:
                print(f"\n❌ Unexpected error: {str(e)}")
                print("Please try again or type /exit to quit.")
    
    def run_with_custom_model(self, model_name: str) -> None:
        """
        Run the chatbot with a custom model.
        
        Args:
            model_name: Name of the Hugging Face model to use
        """
        self.model_loader = ModelLoader(model_name)
        self.run()
    
    def get_conversation_history(self) -> str:
        """
        Get the current conversation history.
        
        Returns:
            Formatted conversation history
        """
        return self.chat_memory.export_conversation()


def main():
    """Main function to run the chatbot interface."""
    # You can customize the model here
    model_name = "distilgpt2"  # Change this to use a different model
    
    interface = ChatbotInterface(model_name=model_name, max_memory_turns=5)
    interface.run()


if __name__ == "__main__":
    main()
