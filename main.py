"""
Main Entry Point

This is the main entry point for the ATG Chatbot assignment.
It orchestrates all components and provides a simple way to run the chatbot.
"""

import sys
import argparse
from interface import ChatbotInterface


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Local Chatbot using Hugging Face Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           # Run with default model (distilgpt2)
  python main.py --model gpt2              # Run with GPT-2 model
  python main.py --memory-turns 3          # Keep only 3 conversation turns
  python main.py --model microsoft/DialoGPT-small --memory-turns 7
        """
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="distilgpt2",
        help="Hugging Face model name (default: distilgpt2)"
    )
    
    parser.add_argument(
        "--memory-turns",
        type=int,
        default=5,
        help="Maximum conversation turns to keep in memory (default: 5)"
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version="ATG Chatbot v1.0.0"
    )
    
    return parser.parse_args()


def main():
    """Main function to run the chatbot."""
    print("🚀 ATG Chatbot Assignment")
    print("=" * 50)
    
    try:
        # Parse command line arguments
        args = parse_arguments()
        
        print(f"📋 Configuration:")
        print(f"   Model: {args.model}")
        print(f"   Memory turns: {args.memory_turns}")
        print()
        
        # Create and run the chatbot interface
        interface = ChatbotInterface(
            model_name=args.model,
            max_memory_turns=args.memory_turns
        )
        
        interface.run()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        print("Please check your installation and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
