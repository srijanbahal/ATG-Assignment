"""
Model Loader Module

This module handles loading and managing Hugging Face text generation models
for the chatbot application.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Optional, Tuple, Dict, Any


class ModelLoader:
    """Handles loading and management of Hugging Face text generation models."""
    
    def __init__(self, model_config: Dict[str, Any] = None):
        """
        Initialize the model loader.
        
        Args:
            model_config: Model configuration dictionary with keys:
                         - name: Model name (default: "distilgpt2")
                         - device: Device to run on (default: "auto")
                         - max_tokens: Maximum tokens to generate (default: 150)
                         - temperature: Sampling temperature (default: 0.7)
        """
        if model_config is None:
            model_config = {}
        
        self.model_name = model_config.get("name", "distilgpt2")
        
        # Handle device configuration intelligently
        device_setting = model_config.get("device", "cpu")
        if device_setting == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device_setting
        
        self.max_tokens = model_config.get("max_tokens", 150)
        self.temperature = model_config.get("temperature", 0.7)
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        
    def load_model(self) -> Tuple[bool, str]:
        """
        Load the model, tokenizer, and create a text generation pipeline.
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        try:
            print(f"Loading model: {self.model_name}")
            
            # Load tokenizer
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            print("Loading model...")
            # Load model without device_map to avoid accelerate dependency
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() and self.device == "cuda" else torch.float32
            )
            
            # Move model to the specified device
            self.model = self.model.to(self.device)
            print(f"✅ Model loaded on {self.device}")
            
            # Create text generation pipeline
            print("Creating text generation pipeline...")
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                device=0 if self.device == "cuda" else -1
            )
            
            print("Model loaded successfully!")
            return True, "Model loaded successfully"
            
        except Exception as e:
            error_msg = f"Failed to load model: {str(e)}"
            print(error_msg)
            return False, error_msg
    
    def generate_response(self, prompt: str) -> str:
        """
        Generate a response using the loaded model.
        
        Args:
            prompt: Input text prompt
            
        Returns:
            Generated response text
        """
        if self.pipeline is None:
            return "Error: Model not loaded. Please load the model first."
        
        try:
            # Generate response
            response = self.pipeline(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                truncation=True
            )
            
            # Extract the generated text
            generated_text = response[0]['generated_text']
            
            # Remove the original prompt from the response
            if generated_text.startswith(prompt):
                response_text = generated_text[len(prompt):].strip()
            else:
                response_text = generated_text.strip()
            
            # Clean up the response (remove incomplete sentences, etc.)
            response_text = self._clean_response(response_text)
            
            return response_text if response_text else "I'm not sure how to respond to that."
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _clean_response(self, text: str) -> str:
        """
        Clean up the generated response text.
        
        Args:
            text: Raw generated text
            
        Returns:
            Cleaned text
        """
        # Remove any remaining prompt fragments
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            # Skip empty lines and lines that look like prompts
            if line and not line.startswith('User:') and not line.startswith('Bot:'):
                cleaned_lines.append(line)
        
        # Join lines and take the first complete sentence
        cleaned_text = ' '.join(cleaned_lines)
        
        # Find the first complete sentence (ending with ., !, or ?)
        sentences = []
        current_sentence = ""
        
        for char in cleaned_text:
            current_sentence += char
            if char in '.!?' and len(current_sentence.strip()) > 10:
                sentences.append(current_sentence.strip())
                break
        
        if sentences:
            return sentences[0]
        else:
            # If no complete sentence found, return first 100 characters
            return cleaned_text[:100].strip()
    
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            return {"status": "Model not loaded"}
        
        return {
            "model_name": self.model_name,
            "device": str(self.model.device) if hasattr(self.model, 'device') else "unknown",
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "status": "loaded"
        }
