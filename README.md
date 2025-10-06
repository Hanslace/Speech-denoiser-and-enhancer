# 🎙️ Speech Enhancement & Noise Reduction (DeepFilterNet + SpeechBrain)

This project provides a **deep-learning-based speech enhancement pipeline** that removes background noise and improves bad / distorted speech using **pretrained models** — DeepFilterNet 3 and SpeechBrain.

---

## 🚀 Features
- ✅ Accepts any audio format (`.wav`, `.mp3`, `.m4a`, `.flac`, etc.)
- ✅ Auto-conversion to 48 kHz mono WAV
- ✅ **DeepFilterNet 2** for real-world noise suppression  
- ✅ **SpeechBrain VoiceBank** for speech spectral enhancement  
- ✅ Optional silence trimming & loudness normalization
- ✅ Fully CPU-compatible (GPU optional)
- ✅ CLI-friendly and Dockerized

---

## 🧩 Requirements

- Python ≥ 3.9
- FFmpeg installed system-wide

### Install FFmpeg
```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg

### Optional arguments:
-o, --output          Custom output file path
--backend             auto | deepfilternet | speechbrain
--no-trim             Disable silence trimming
--no-normalize        Disable loudness normalization
