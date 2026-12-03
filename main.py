import os
import site
from pathlib import Path

from faster_whisper import WhisperModel
from convert import video_to_mp3
from rich.progress import Progress

model_size = "small.en"
CUDA_RUNTIME_ERROR_HINTS = (
    "cublas",
    "cudnn",
    "cuda",
    "dll",
    "cannot be loaded",
)


def is_cuda_runtime_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(hint in message for hint in CUDA_RUNTIME_ERROR_HINTS)


def configure_windows_cuda_runtime() -> None:
    if os.name != "nt":
        return

    candidate_roots = [Path(path) for path in site.getsitepackages()]
    runtime_dirs = []

    for root in candidate_roots:
        for relative in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            dll_dir = root / relative
            if dll_dir.exists():
                runtime_dirs.append(dll_dir)

    # Ensure CUDA/cuDNN DLLs from pip wheels are discoverable by Windows loader.
    for dll_dir in runtime_dirs:
        os.add_dll_directory(str(dll_dir))

    if runtime_dirs:
        existing_path = os.environ.get("PATH", "")
        prepend = os.pathsep.join(str(path) for path in runtime_dirs)
        os.environ["PATH"] = prepend + os.pathsep + existing_path


def load_model(prefer_cuda: bool = True):
    configure_windows_cuda_runtime()

    if prefer_cuda:
        try:
            # Run on GPU with FP16
            model = WhisperModel(model_size, device="cuda", compute_type="float16")
            print("Running on GPU (CUDA)")
            return model, "cuda"
        except Exception as e:
            print(f"CUDA unavailable at model load, trying CPU. Reason: {e}")

    # Fall back to CPU with INT8
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    print("Running on CPU")
    return model, "cpu"


def transcribe(model: WhisperModel, audio_file: str):
    segments, info = model.transcribe(audio_file, beam_size=5)
    return segments, info


def write_transcript(save_path: str, segments, duration: float):
    with open(save_path, "w", encoding="utf-8") as f:
        with Progress() as p:
            t = p.add_task("Transcribing...", total=duration)
            for segment in segments:
                f.write(f"{segment.text}\n")
                duration_transcribed = segment.end - segment.start
                p.update(t, advance=duration_transcribed)


if __name__ == "__main__":
    print("""
                                    
  ▄▄▄▄▄▄▄    ▄▄▄▄▄▄▄                
 █▀▀██▀▀▀▀  █▀▀██▀▀▀▀            █▄ 
    ██         ██               ▄██▄
    ██   ▄███▄ ██   ▄█▀█▄▀██ ██▀ ██ 
    ██   ██ ██ ██   ██▄█▀  ███   ██ 
    ▀██▄▄▀███▀ ▀██▄▄▀█▄▄▄▄██ ██▄▄██ 
                                    
                                    
""")
    print("Loading model...", end=" ")
    model, device_mode = load_model(prefer_cuda=True)
    input_path = Path(
        input("Enter the path to the video/audio file: ").strip()
    ).expanduser()
    input_file = str(input_path)
    input_name = input_path.stem
    audio_file = ""
    if input_path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
        print("Extracting audio from video...")
        audio_file = "input/audio.mp3"
        video_to_mp3(input_file, audio_file)
        print(f"Audio extracted and saved as {audio_file}")
    elif input_path.suffix.lower() == ".mp3":
        audio_file = input_file
    else:
        print(
            "Unsupported file format. Please provide a video file (mp4, avi, mkv, mov) or an audio file (mp3)."
        )
        exit(1)

    save_path = f"output/{input_name}.txt"
    segments, info = transcribe(model, audio_file)
    duration = info.duration
    print(f"Audio duration: {duration:.2f} seconds\n\n")

    try:
        write_transcript(save_path, segments, duration)
    except RuntimeError as e:
        # Some CUDA issues only appear once we start iterating the segment generator.
        if device_mode == "cuda" and is_cuda_runtime_error(e):
            print(f"\nCUDA runtime failed during transcription: {e}")
            print("Retrying on CPU...")

            model, device_mode = load_model(prefer_cuda=False)
            segments, info = transcribe(model, audio_file)
            duration = info.duration
            print(f"Audio duration (CPU retry): {duration:.2f} seconds\n")

            write_transcript(save_path, segments, duration)
        else:
            raise

    print("Transcription completed.")
