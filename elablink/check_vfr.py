""" This script crawls every video in a folder and checks if it has a variable frame rate (vfr) """

import argparse
import subprocess
import os
import json
import glob

def check_vfr(path):
    #result = subprocess.run(["ffprobe","-v","quiet", "-print_format","json","-show_streams", path], capture_output=True, text=True, shell=True)
    #print(path)
    result = subprocess.run([f"ffprobe -v quiet -print_format json -show_streams {path}"], capture_output=True, text=True, shell=True)

    #print(result)
    output = result.stdout
    #print(output)

    dic = json.loads(output)

    streams = dic["streams"]
    for stream in streams:
        if "avg_frame_rate" not in stream or stream["avg_frame_rate"] == "0/0":
            continue

        if stream["avg_frame_rate"].split("/")[1] != "1":
            print("Found vfr, avg_frame_rate=" + stream["avg_frame_rate"])
            return True

    return False

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Check which videos in a dir contain a variable frame rate (vfr)")

    parser.add_argument("dir", type=str, help="Path to the video/directory with videos.")
    parser.add_argument("-d", "--aaaaaa", type=str, help="Useless dummy arg")

    args = parser.parse_args()

    video_extensions = [".mp4", ".MP4", ".mov", ".MOV", ".avi", ".m4v"]

    files = []
    for extension in video_extensions:
        files += glob.glob(os.path.join(args.dir, "*"+extension))

    have_vfr = 0
    for file in files:
        #print(file)
        if check_vfr(file):
            print(f"Has vfr: {file}")
            have_vfr += 1

    print(f"{have_vfr}/{len(files)} videos have vfr.")
        