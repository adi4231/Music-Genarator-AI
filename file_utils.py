# file_utils.py
import os
import logging
from audiocraft.models import musicgen
import torch

def ensure_directory_exists(path):
    """Create a directory if it does not already exist."""
    if not os.path.exists(path):
        os.makedirs(path)
        logging.info(f"Directory created at {path}")
    else:
        logging.info(f"Directory already exists at {path}")

def load_model(model_name, model_class, device=None):
    """
    Load the MusicGen model directly from source (avoiding serialization issues).
    If no device is provided, automatically set to 'cuda' if available, else 'cpu'.
    """
    # Automatically select device if not specified
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logging.info(f"Loading the pre-trained model on device: {device}")
    model = model_class.get_pretrained(f'facebook/musicgen-{model_name}', device=device)
    return model

