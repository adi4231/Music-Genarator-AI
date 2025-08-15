import os
import logging
import torch
import torchaudio
from audiocraft.models import musicgen
from file_utils import ensure_directory_exists, load_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("audio_generation.log"),
        logging.StreamHandler()
    ]
)

def generate_audio(prompt):
    output_dir = 'audio_output'

    # Ensure output directory exists
    ensure_directory_exists(output_dir)

    # model training
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(model_name='medium', model_class=musicgen.MusicGen, device=device)
    model.set_generation_params(duration=10)
    logging.info("MusicGen model ready for generation.")

    # generate audio
    res = model.generate([prompt], progress=True)
    logging.info("Audio generation started for prompt: '%s'", prompt)
    
    # save in respective directory
    for i, audio in enumerate(res):
        output_file = os.path.join(output_dir, f'generated_audio_medium_new2.0_{i + 1}.wav')
        
        # Move the audio tensor to the CPU for saving
        audio_cpu = audio.cpu()
        logging.info(f"Audio tensor shape before saving: {audio_cpu.shape}")

        if audio_cpu.dim() == 1:
            audio_cpu = audio_cpu.unsqueeze(0)
        

        if audio_cpu.dim() == 2:
            torchaudio.save(output_file, audio_cpu, sample_rate=32000)
            logging.info(f"Saved: {output_file}")
        else:
            logging.warning(f"Skipping saving for audio {i + 1}, unexpected shape: {audio_cpu.shape}")

if __name__ == "__main__":
    prompt = "Futuristic cyberpunk with distorted guitars, heavy industrial beats, and eerie vocal samples"
    generate_audio(prompt)
