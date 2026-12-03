```                                
  ▄▄▄▄▄▄▄    ▄▄▄▄▄▄▄                
 █▀▀██▀▀▀▀  █▀▀██▀▀▀▀            █▄ 
    ██         ██               ▄██▄
    ██   ▄███▄ ██   ▄█▀█▄▀██ ██▀ ██ 
    ██   ██ ██ ██   ██▄█▀  ███   ██ 
    ▀██▄▄▀███▀ ▀██▄▄▀█▄▄▄▄██ ██▄▄██                                 
```  

Convert video or audio files into plain text using Faster-Whisper with one simple python script.

## What it does

- Accepts a video file (`.mp4`, `.avi`, `.mkv`, `.mov`) or an `.mp3` file.
- Extracts audio from video files.
- Transcribes speech to text.
- Saves the result to the `output/` folder as `<input-name>.txt`.

## Requirements

- Python 3.11+
- FFmpeg available on your system path (required by MoviePy)

### Optional GPU Requirements (Windows)

If you want GPU transcription with `faster-whisper` + `ctranslate2==4.7.1`, install:

- CUDA 12.x runtime (must include `cublas64_12.dll`)
- cuDNN 9 for CUDA 12
- Microsoft Visual C++ runtime

This project also supports a Python-virtualenv runtime path using:

- `nvidia-cublas-cu12`
- `nvidia-cudnn-cu12`

The app adds these wheel DLL directories to the Windows loader path at startup.

If these libraries are missing or not on `PATH`, transcription may fail with errors like:

```text
RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
```

This can appear after startup (at `0%` progress) because transcription starts when segment generation is iterated.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
uv sync
```

## Run

```bash
uv run main.py
```

When prompted, enter the path to your input file.

Example:

```text
Enter the path to the video file: sample.mp4
```

You can also use absolute Windows paths, relative paths, or slash-separated paths like `C:/Users/name/video.mp4`.

Output file:

```text
output/sample.txt
```

## Notes

- The app tries CUDA first, then falls back to CPU automatically.
- If transcription is slow, use shorter media files or run on a CUDA-enabled machine.

## Quick Diagnostics

Run these from the project root:

```bash
uv run python -c "import ctranslate2; print(ctranslate2.__version__)"
uv run python -c "from ctranslate2 import cuda; print(cuda.get_device_count())"
where cublas64_12.dll
```

- If `where cublas64_12.dll` returns no path, CUDA runtime is not visible to your shell.
- If GPU checks fail, the app will retry on CPU mode automatically.
