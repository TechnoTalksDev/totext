from faster_whisper import WhisperModel
from convert import video_to_mp3

model_size = "small.en"

try:
    # raise Exception("Failed CUDA")  # Simulate CUDA unavailable for testing 
    # Run on GPU with FP16
    model = WhisperModel(model_size, device="cuda", compute_type="float16")
    print("Running on GPU (CUDA)")
except Exception:
    # Fall back to CPU with INT8 if CUDA libraries are unavailable
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    print("CUDA unavailable, running on CPU")


def transcribe(audio_file: str):
    segments, info = model.transcribe(audio_file, beam_size=5)
    return segments, info


if __name__ == "__main__":
    input_file = input("Enter the path to the video file: ")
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

    segments, info = transcribe(audio_file)

    save_path = f"output/{input_name}.txt"
    with open(save_path, "w") as f:
        for segment in segments:
            f.write(f"{segment.text}\n")
            # f.write(f"{segment['start']} --> {segment['end']}\n")
            # f.write(f"{segment['text']}\n\n")
            # print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

    print("Transcription completed.")
