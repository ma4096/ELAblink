from elablink.ELAblink import ELAblink
import argparse

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Use the ELAblink system/model on a video or camera")

    parser.add_argument("path", type=str, help="Path to the video or 0 for webcam")
    parser.add_argument("-d", "--display", action="store_true", help="Show the annotated output")

    args = parser.parse_args()

    ela = ELAblink()
    if args.path == "0":
        ela.infer_video(0, show=args.display)
    else:
        ela.infer_video(args.path, show=args.display)