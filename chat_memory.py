"""
Chat Memory Module

This module handles conversation history management using a sliding window
mechanism to maintain context for multi-turn conversations.
"""

from typing import List, Tuple
from collections import deque


class ChatMemory:
    """Manages conversation history with a sliding window buffer."""
    
    def __init__(self, max_turns: int = 5):
        """
        Initialize the chat memory buffer.
        
        Args:
            max_turns: Maximum number of conversation turns to keep in memory
                      (each turn includes both user message and bot response)
        """
        self.max_turns = max_turns
        self.conversation_history = deque(maxlen=max_turns * 2)  # *2 because each turn has user + bot
        self.turn_count = 0
    
    def add_user_message(self, message: str) -> None:
        """
        Add a user message to the conversation history.
        
        Args:
            message: The user's input message
        """
        self.conversation_history.append(f"User: {message}")
    
    def add_bot_response(self, response: str) -> None:
        """
        Add a bot response to the conversation history.
        
        Args:
            response: The bot's response message
        """
        self.conversation_history.append(f"Bot: {response}")
        self.turn_count += 1
    
    def get_context_prompt(self) -> str:
        """
        Generate a context prompt from the conversation history.
        
        Returns:
            Formatted string containing the recent conversation context
        """
        if not self.conversation_history:
            return ""
        
        # Join all conversation history
        context = "\n".join(self.conversation_history)
        return context
    
    def get_full_prompt(self, current_user_input: str) -> str:
        """
        Generate a complete prompt including context and current user input.
        
        Args:
            current_user_input: The current user message
            
        Returns:
            Complete prompt string for the model
        """
        context = self.get_context_prompt()
        
        if context:
            # Include context and current input
            full_prompt = f"{context}\nUser: {current_user_input}\nBot:"
        else:
            # First message, no context
            full_prompt = f"User: {current_user_input}\nBot:"
        
        return full_prompt
    
    def clear_memory(self) -> None:
        """Clear the conversation history."""
        self.conversation_history.clear()
        self.turn_count = 0
    
    def get_memory_stats(self) -> dict:
        """
        Get statistics about the current memory state.
        
        Returns:
            Dictionary containing memory statistics
        """
        return {
            "max_turns": self.max_turns,
            "current_turns": self.turn_count,
            "messages_in_memory": len(self.conversation_history),
            "memory_full": len(self.conversation_history) >= self.max_turns * 2
        }
    
    def get_recent_conversation(self, num_turns: int = None) -> List[str]:
        """
        Get the most recent conversation turns.
        
        Args:
            num_turns: Number of turns to retrieve (default: all available)
            
        Returns:
            List of conversation messages
        """
        if num_turns is None:
            return list(self.conversation_history)
        
        # Calculate how many messages to return (each turn = 2 messages)
        num_messages = min(num_turns * 2, len(self.conversation_history))
        return list(self.conversation_history)[-num_messages:]
    
    def set_max_turns(self, max_turns: int) -> None:
        """
        Update the maximum number of turns to keep in memory.
        
        Args:
            max_turns: New maximum number of turns
        """
        self.max_turns = max_turns
        
        # Create new deque with updated maxlen
        old_history = list(self.conversation_history)
        self.conversation_history = deque(maxlen=max_turns * 2)
        
        # Add back the most recent messages that fit in the new limit
        messages_to_keep = min(len(old_history), max_turns * 2)
        for message in old_history[-messages_to_keep:]:
            self.conversation_history.append(message)
    
    def export_conversation(self) -> str:
        """
        Export the entire conversation history as a formatted string.
        
        Returns:
            Formatted conversation history
        """
        if not self.conversation_history:
            return "No conversation history."
        
        return "\n".join(self.conversation_history)
    
    def import_conversation(self, conversation_text: str) -> bool:
        """
        Import conversation history from a formatted string.
        
        Args:
            conversation_text: Formatted conversation history
            
        Returns:
            True if successful, False otherwise
        """
        try:
            lines = conversation_text.strip().split('\n')
            self.clear_memory()
            
            for line in lines:
                line = line.strip()
                if line and (line.startswith('User:') or line.startswith('Bot:')):
                    self.conversation_history.append(line)
                    if line.startswith('Bot:'):
                        self.turn_count += 1
            
            return True
        except Exception:
            return False
