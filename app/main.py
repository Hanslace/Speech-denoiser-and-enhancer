#!/usr/bin/env python3
import os
import sys
import argparse
import tempfile
import subprocess
import uuid
import numpy as np
import soundfile as sf
import librosa
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings("ignore", module="df")
warnings.filterwarnings("ignore", module="df.enhance")
warnings.filterwarnings("ignore", module="speechbrain")


os.chdir(os.path.join(os.path.dirname(__file__), "audio_examples"))
# --------------------------
# Optional Imports (graceful)
# --------------------------
_DFN_READY = True
_SB_READY = True

try:
    # DeepFilterNet wrapper
    from df.enhance import enhance as df_enhance, init_df, load_audio, save_audio  
except Exception:
    _DFN_READY = False

try:
    from speechbrain.inference import SpectralMaskEnhancement
    import torchaudio 
except Exception:
    _SB_READY = False


# --------------------------
# FFmpeg helpers
# --------------------------
def _have_ffmpeg() -> bool:
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return out.returncode == 0
    except Exception:
        return False


def convert_to_wav_48k_mono(input_path: str) -> str:
    """Convert any audio file to 48kHz mono WAV using ffmpeg."""
    if not _have_ffmpeg():
        raise RuntimeError("FFmpeg not found on PATH. Install ffmpeg system-wide.")

    tmp_wav = os.path.join(tempfile.gettempdir(), f"enh_in_{uuid.uuid4().hex}.wav")
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "48000",
        "-vn",
        "-hide_banner", "-loglevel", "error",
        tmp_wav
    ]
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.exists(tmp_wav):
        raise RuntimeError("FFmpeg failed to decode/convert the input file.")
    return tmp_wav


# --------------------------
# Enhancement: DeepFilterNet
# --------------------------
def enhance_with_deepfilternet(input_wav_48k: str) -> np.ndarray:
    """Run DeepFilterNet3 pretrained model and return enhanced mono 48k audio."""
    if not _DFN_READY:
        raise RuntimeError("DeepFilterNet not installed/loaded.")

    # Initialize DF model
    model, df_state, _ = init_df()
    noisy_audio, _ = load_audio(input_wav_48k)
    clean_audio = df_enhance(model, df_state, noisy_audio)

    # Convert tensor → numpy
    if hasattr(clean_audio, "cpu"):
        clean_audio = clean_audio.cpu().numpy()
    if clean_audio.ndim > 1:
        clean_audio = clean_audio[0]
    return clean_audio.astype(np.float32)


# --------------------------
# Enhancement: SpeechBrain
# --------------------------
def enhance_with_speechbrain(input_wav_48k: str) -> np.ndarray:
    """Run SpeechBrain spectral mask enhancement model."""
    if not _SB_READY:
        raise RuntimeError("SpeechBrain/torchaudio not installed/loaded.")

    # Load and resample to 16k
    y, _ = sf.read(input_wav_48k, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = librosa.to_mono(y.T)
    y16 = librosa.resample(y, orig_sr=48000, target_sr=16000)

    enhancer = SpectralMaskEnhancement.from_hparams(source="speechbrain/mtl-mimic-voicebank")
    tmp_in = os.path.join(tempfile.gettempdir(), f"sb_in_{uuid.uuid4().hex}.wav")
    sf.write(tmp_in, y16, 16000)
    enhanced = enhancer.enhance_file(tmp_in)  # torch tensor [1, T]
    enhanced_np = enhanced.squeeze(0).cpu().numpy().astype(np.float32)

    # Back to 48k for output consistency
    enhanced_48k = librosa.resample(enhanced_np, orig_sr=16000, target_sr=48000)
    os.remove(tmp_in)
    return enhanced_48k


# --------------------------
# Post-processing
# --------------------------
def loudness_normalize_peak(x: np.ndarray, peak=0.98) -> np.ndarray:
    if x.size == 0:
        return x
    m = np.max(np.abs(x))
    if m < 1e-8:
        return x
    return (x / m * peak).astype(np.float32)


def trim_silence(x: np.ndarray, sr=48000, top_db=25) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(x, top_db=top_db)
    return trimmed if trimmed.size > 0 else x


# --------------------------
# Main enhancement pipeline
# --------------------------
def enhance_file(input_path: str, output_path: str, backend: str = "auto",
                 do_trim: bool = True, normalize: bool = True) -> str:
    tmp_in = convert_to_wav_48k_mono(input_path)
    y_enh = None
    used = None

    if backend in ("auto", "deepfilternet"):
        try:
            y_enh = enhance_with_deepfilternet(tmp_in)
            used = "deepfilternet3"
        except Exception as e:
            if backend == "deepfilternet":
                raise
            sys.stderr.write(f"[warn] DeepFilterNet failed: {e}\n")

    if y_enh is None and backend in ("auto", "speechbrain"):
        y_enh = enhance_with_speechbrain(tmp_in)
        used = "speechbrain-voicebank"

    if y_enh is None:
        raise RuntimeError("No enhancement backend succeeded. Check dependencies.")

    if do_trim:
        y_enh = trim_silence(y_enh)
    if normalize:
        y_enh = loudness_normalize_peak(y_enh)

    sf.write(output_path, y_enh, 48000)
    os.remove(tmp_in)
    return used


# --------------------------
# CLI
# --------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Deep pretrained speech enhancement: kill noise, fix bad speech.")
    p.add_argument("input", help="Input audio file (any common format)")
    p.add_argument("-o", "--output", default=None, help="Output WAV path (default: <input>_enhanced.wav)")
    p.add_argument("--backend", choices=["auto", "deepfilternet", "speechbrain"], default="auto",
                   help="Which model backend to use (default: auto)")
    p.add_argument("--no-trim", action="store_true", help="Disable silence trimming")
    p.add_argument("--no-normalize", action="store_true", help="Disable normalization")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.input):
        sys.exit("Input file not found.")

    base, _ = os.path.splitext(args.input)
    out = args.output or f"{base}_enhanced.wav"

    backend_used = enhance_file(
        args.input,
        out,
        backend=args.backend,
        do_trim=not args.no_trim,
        normalize=not args.no_normalize
    )

    print(f"✅ Enhanced audio saved: {out}")
    print(f"🎯 Backend used: {backend_used}")


if __name__ == "__main__":
    main()
