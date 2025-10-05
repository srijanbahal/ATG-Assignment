"""
Main Entry Point

This is the main entry point for the ATG Chatbot assignment.
It orchestrates all components and provides a simple way to run the chatbot.
"""

import sys
import argparse
from interface import ChatbotInterface
from config_loader import ConfigLoader


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Local Chatbot using Hugging Face Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           # Run with settings from config.json
  python main.py --model gpt2              # Override model from command line
  python main.py --memory-turns 3          # Override memory turns from command line
  python main.py --model microsoft/DialoGPT-small --memory-turns 7
        """
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face model name (overrides config file)"
    )
    
    parser.add_argument(
        "--memory-turns",
        type=int,
        default=None,
        help="Maximum conversation turns to keep in memory (overrides config file)"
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
        
        # Load configuration
        config_loader = ConfigLoader()
        
        # Override config with command line arguments if provided
        if args.model is not None:
            config_loader.set_config("model.name", args.model)
            print(f"📝 Overriding model from command line: {args.model}")
        
        if args.memory_turns is not None:
            config_loader.set_config("memory.max_turns", args.memory_turns)
            print(f"📝 Overriding memory turns from command line: {args.memory_turns}")
        
        # Display configuration
        config_info = config_loader.get_config_info()
        print(f"📋 Configuration:")
        print(f"   Config file: {config_info['config_file']}")
        print(f"   Model: {config_info['model_name']}")
        print(f"   Memory turns: {config_info['max_memory_turns']}")
        print(f"   Max tokens: {config_info['model_max_tokens']}")
        print(f"   Temperature: {config_info['model_temperature']}")
        print(f"   Device: {config_info['model_device']}")
        print()
        
        # Create and run the chatbot interface
        interface = ChatbotInterface(config_loader)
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
