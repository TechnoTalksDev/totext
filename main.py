from faster_whisper import WhisperModel
from convert import video_to_mp3
from rich.progress import Progress

model_size = "small.en"


def load_model():
    try:
        # raise Exception("Failed CUDA")  # Simulate CUDA unavailable for testing
        # Run on GPU with FP16
        model = WhisperModel(model_size, device="cuda", compute_type="float16")

        print("Running on GPU (CUDA)")
    except Exception as e:
        # Fall back to CPU with INT8 if CUDA libraries are unavailable
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print(f"CUDA unavailable, running on CPU. Reason: {e}")
    return model


def transcribe(model: WhisperModel, audio_file: str):
    segments, info = model.transcribe(audio_file, beam_size=5)
    return segments, info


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
    model = load_model()
    input_file = "input/" + input(
        "Enter the path to the video/audio file (in input/): "
    )
    input_name = input_file.split("/")[-1].split(".")[0]
    audio_file = ""
    if input_file.endswith((".mp4", ".avi", ".mkv", ".mov")):
        print("Extracting audio from video...")
        audio_file = "input/audio.mp3"
        video_to_mp3(input_file, audio_file)
        print(f"Audio extracted and saved as {audio_file}")
    elif input_file.endswith(".mp3"):
        audio_file = input_file
    else:
        print(
            "Unsupported file format. Please provide a video file (mp4, avi, mkv, mov) or an audio file (mp3)."
        )
        exit(1)

    segments, info = transcribe(model, audio_file)
    duration = info.duration
    print(f"Audio duration: {duration:.2f} seconds\n\n")

    save_path = f"output/{input_name}.txt"
    with open(save_path, "w") as f:
        with Progress() as p:
            t = p.add_task("Transcribing...", total=duration)
            for segment in segments:
                f.write(f"{segment.text}\n")
                duration_transcribed = segment.end - segment.start
                p.update(t, advance=duration_transcribed)
                # print(
                #     "[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text)
                # )

    print("Transcription completed.")
