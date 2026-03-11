from moviepy import VideoFileClip

def video_to_mp3(input_file: str, output_file: str) -> None:
    # Load the video file
    video = VideoFileClip(input_file)
    
    # Extract the audio and save it as an MP3 file
    video.audio.write_audiofile(output_file)