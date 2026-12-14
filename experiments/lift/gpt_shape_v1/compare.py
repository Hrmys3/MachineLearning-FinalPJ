"""Stack two synchronized GPT-Direct v1 replays, preserving both camera views."""
import argparse
import json
import subprocess
from pathlib import Path


def check_replay(path):
    fields = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path),
    ])
    expected = {"width": 1088, "height": 720, "avg_frame_rate": "20/1", "nb_frames": "101"}
    if json.loads(fields)["streams"] != [expected]:
        raise ValueError(f"{path} must be a 1088×720 v1 replay with 101 frames at 20 Hz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("top", type=Path)
    parser.add_argument("bottom", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path in (args.top, args.bottom):
        check_replay(path)
    subprocess.run([
        "ffmpeg", "-v", "error", "-n", "-i", str(args.top), "-i", str(args.bottom),
        "-filter_complex", "[0:v][1:v]vstack=inputs=2", "-an", "-c:v", "libx264",
        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output),
    ], check=True)


if __name__ == "__main__":
    main()
