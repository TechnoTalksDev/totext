# ToText

ToText converts a video or MP3 file into plain text using Faster-Whisper.

## What it does

- Accepts a video file (`.mp4`, `.avi`, `.mkv`, `.mov`) or an `.mp3` file.
- Extracts audio from video files.
- Transcribes speech to text.
- Saves the result to the `output/` folder as `<input-name>.txt`.

## Requirements

- Python 3.11+
- FFmpeg available on your system path (required by MoviePy)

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
Enter the path to the video file: input/sample.mp4
```

Output file:

```text
output/sample.txt
```

## Notes

- The app tries CUDA first, then falls back to CPU automatically.
- If transcription is slow, use shorter media files or run on a CUDA-enabled machine.
