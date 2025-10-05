"""
Configuration Loader Module

This module handles loading and managing configuration settings from JSON files.
"""

import json
import os
from typing import Dict, Any, Optional
import torch


class ConfigLoader:
    """Handles loading and managing configuration settings."""
    
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize the configuration loader.
        
        Args:
            config_file: Path to the configuration file
        """
        self.config_file = config_file
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Returns:
            Configuration dictionary
        """
        default_config = {
            "model": {
                "name": "distilgpt2",
                "description": "Default model for the chatbot",
                "max_tokens": 150,
                "temperature": 0.7,
                "device": "cpu"
            },
            "memory": {
                "max_turns": 5,
                "description": "Maximum number of conversation turns to keep in memory"
            },
            "interface": {
                "welcome_message": True,
                "show_thinking": True,
                "description": "Interface display settings"
            }
        }
        
        if not os.path.exists(self.config_file):
            print(f"⚠️  Config file '{self.config_file}' not found. Using default configuration.")
            self._save_config(default_config)
            return default_config
        
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Merge with defaults to ensure all required keys exist
            merged_config = self._merge_configs(default_config, config)
            return merged_config
            
        except (json.JSONDecodeError, FileNotFoundError, PermissionError) as e:
            print(f"⚠️  Error loading config file '{self.config_file}': {str(e)}")
            print("Using default configuration.")
            return default_config
    
    def _merge_configs(self, default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge user configuration with default configuration.
        
        Args:
            default: Default configuration dictionary
            user: User configuration dictionary
            
        Returns:
            Merged configuration dictionary
        """
        merged = default.copy()
        
        for key, value in user.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
    def _save_config(self, config: Dict[str, Any]) -> None:
        """
        Save configuration to file.
        
        Args:
            config: Configuration dictionary to save
        """
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            print(f"✅ Configuration saved to '{self.config_file}'")
        except (PermissionError, OSError) as e:
            print(f"⚠️  Could not save config file: {str(e)}")
    
    def get_model_name(self) -> str:
        """
        Get the model name from configuration.
        
        Returns:
            Model name string
        """
        return self.config.get("model", {}).get("name", "distilgpt2")
    
    def get_max_memory_turns(self) -> int:
        """
        Get the maximum memory turns from configuration.
        
        Returns:
            Maximum memory turns
        """
        return self.config.get("memory", {}).get("max_turns", 5)
    
    def get_model_config(self) -> Dict[str, Any]:
        """
        Get the complete model configuration.
        
        Returns:
            Model configuration dictionary
        """
        return self.config.get("model", {})
    
    def get_memory_config(self) -> Dict[str, Any]:
        """
        Get the complete memory configuration.
        
        Returns:
            Memory configuration dictionary
        """
        return self.config.get("memory", {})
    
    def get_interface_config(self) -> Dict[str, Any]:
        """
        Get the complete interface configuration.
        
        Returns:
            Interface configuration dictionary
        """
        return self.config.get("interface", {})
    
    def get_config(self, key: Optional[str] = None) -> Any:
        """
        Get configuration value(s).
        
        Args:
            key: Configuration key (e.g., "model.name" for nested access)
                 If None, returns the entire configuration
            
        Returns:
            Configuration value or entire config if key is None
        """
        if key is None:
            return self.config
        
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return None
    
    def set_config(self, key: str, value: Any) -> None:
        """
        Set a configuration value.
        
        Args:
            key: Configuration key (e.g., "model.name" for nested access)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        self._save_config(self.config)
    
    def reload_config(self) -> None:
        """Reload configuration from file."""
        self.config = self._load_config()
    
    def get_config_info(self) -> Dict[str, Any]:
        """
        Get configuration information summary.
        
        Returns:
            Dictionary containing configuration summary
        """
        return {
            "config_file": self.config_file,
            "model_name": self.get_model_name(),
            "max_memory_turns": self.get_max_memory_turns(),
            "model_max_tokens": self.get_config("model.max_tokens"),
            "model_temperature": self.get_config("model.temperature"),
            "model_device": self.get_config("model.device")
        }
