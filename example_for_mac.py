import torch
import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS
import datetime.datetime as dt
# Use MPS with float32 to avoid float64 compatibility issues
device = "mps" if torch.backends.mps.is_available() else "cpu"
map_location = torch.device(device)

# Set default dtype to float32 for MPS compatibility
torch.set_default_dtype(torch.float32)

torch_load_original = torch.load
def patched_torch_load(*args, **kwargs):
    if 'map_location' not in kwargs:
        kwargs['map_location'] = map_location
    return torch_load_original(*args, **kwargs)

torch.load = patched_torch_load

model = ChatterboxTurboTTS.from_pretrained(device=device)
text = "[clear throat]  Today is the day. I want to move like a titan at dawn, sweat like a god forging lightning. No more excuses. From now on, my mornings will be temples of discipline. I am going to work out like the gods… every damn day."

# If you want to synthesize with a different voice, specify the audio prompt
AUDIO_PROMPT_PATH = "/Users/nandeesh/Downloads/2.mp3"
wav = model.generate(
    text, 
    audio_prompt_path=AUDIO_PROMPT_PATH,
    exaggeration=1.0,
    cfg_weight=0.5
    )
ta.save(f"news_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav", wav, model.sr)
