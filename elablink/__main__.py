from ELAblink import ELAblink
from BlinkKNN import BlinkDetector
import argparse
import os
import glob
import json

import matplotlib.pyplot as plt
import scipy.signal as sps

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Use the ELAblink system/model on a video or camera")

    parser.add_argument("path", type=str, help="Path to the video/directory with videos or 0 for webcam, to dataset directory if in training mode (-t).")

    parser.add_argument("-d", "--display", action="store_true", help="Show the annotated output")
    parser.add_argument("-t", "--train", action="store_true", help="Train on a dataset. Pass the dataset directory as path.")
    parser.add_argument("-c", "--checkpoint", action="store_true", help="Load parsed datasets from the models/training_data_checkpoint.pkl file instead of reparsing them. Only reparses the target (ELAblink.py)")
    parser.add_argument("-e", "--end_after", type=int, default=-1, help="Video inference will end after that frame number.")
    parser.add_argument("-s", "--save", type=str, default="dontsave", help="Save the ELA for every frame to a json file (give the path)")
    parser.add_argument("-y", "--yes", action="store_true", help="Dont show plots after finishing the video/inference")

    # model selection
    parser.add_argument("--mpm", type=str, help="Path to the mediapipe model")
    parser.add_argument("--bm", type=str, help="Path to the blink detection model")
    parser.add_argument("--cm", type=str, help="Path to the correction model")

    args = parser.parse_args()

    dire = os.path.dirname(os.path.realpath(__file__))
    #ela = ELAblink(blink_model_path=os.path.join(dire, "models/blink_svm_model_new.pkl"))
    ela = ELAblink(
        mediapipe_model_path = args.mpm,
        blink_model_path = args.bm,
        correction_model_path = args.cm
    )
    #ela = ELAblink()

    config = {
        "filter": lambda sig: sps.savgol_filter(sig, 13, 7),
        "show": args.display,
        "train_mode": args.train,
        "checkpoint_mode": args.checkpoint,
        "offline_mode": False,
        "end_after": args.end_after
    }

    if os.path.isdir(args.path):
        # specifically for UTA-RLDD files/folders flattened.
        zero, five, ten = [], [], []
        files = glob.glob(os.path.join(args.path, "**/*"), recursive=True)

        for f in files:
            rdict = ela.infer_video(f, config=config)
            
            basename = os.path.basename(f)
            if basename.startswith("0"):
                zero.append(rdict)
            elif basename.startswith("5"):
                five.append(rdict)
            elif basename.startswith("10"):
                ten.append(rdict)

        #for i in zero:
        #for i in five:
        #for i in ten:

        plt.title("Feature clusters")
        plt.show()

    # for single files/webcam
    else: 
        rdict = ela.infer_video(args.path, config=config)

        # plotting
        if not args.yes:
            # dont use time, use frames
            plt.plot(rdict["ELA_mixed"], label="ELA raw")
            plt.plot(rdict["ELA_corrected"], label="ELA corrected")
            plt.plot(rdict["ELA_corrected_filtered"], label="ELA cor fil")

            plt.legend()
            plt.show()

            # get and show blinks


        if args.save != "dontsave":
            with open(args.save, "w") as f:
                json.dump({
                    "ELA_raw": list(rdict["ELA_mixed"]),
                    "ELA_corrected": list(rdict["ELA_corrected"]),
                    "facial_angles": list(rdict["facial_angles"]),
                    "FPS": rdict["fps"],
                    "total_frames": rdict["total_frames"]
                }, f, indent=4)


    """
    if not args.train:
        print(args.path)
        if args.path == "0":
            #elas,_,rdict = ela.infer_video(0, show=args.display)
            rdict = ela.infer_video(0, config=config)
            print("AAAAAAAAa")
            #print(rdict)
        else:
            if os.path.isdir(args.path):
                # specifically for UTA-RLDD files/folders flattened.
                zero, five, ten = [], [], []
                files = glob.glob(os.path.join(args.path, "**/*"), recursive=True)
                for f in files:
                    elas,_,rdict = ela.infer_video(f, show=args.display, end_after=args.end_after)
                    
                    basename = os.path.basename(f)
                    if basename.startswith("0"):
                        zero.append(rdict)
                    elif basename.startswith("5"):
                        five.append(rdict)
                    elif basename.startswith("10"):
                        ten.append(rdict)

                for i in zero:
                    plt.scatter(i["t_opening"], i["t_ete"], color="r")
                for i in five:
                    plt.scatter(i["t_opening"], i["t_ete"], color="g")
                for i in ten:
                    plt.scatter(i["t_opening"], i["t_ete"], color="b")

                plt.title("Feature clusters")
                plt.show()
                
            else:
                elas,_,rdict = ela.infer_video(args.path, show=args.display, end_after=args.end_after)

        if not args.yes:
            print("End to end:", rdict["t_ete"])        
            plt.boxplot([rdict["t_closing"], rdict["t_closed"], rdict["t_opening"]])
            plt.show()
            for i in range(rdict["len"]):
                plt.plot(rdict["blink_local_times"][i], rdict["blinks_adapted_curves"][i])
            plt.show()

            # show raw vs filtered
            plt.plot(elas, label="raw")
            plt.plot(rdict["sg_filtered"], label="filtered")
            plt.plot(rdict["ELAs_corrected"], label="corrected")
            plt.show()

        if args.save != "dontsave":
            with open(args.save, "w") as f:
                json.dump({
                    "ELA": list(elas),
                    "ELA_corrected": list(rdict["ELAs_corrected"]),
                    "facial_angles": list(rdict["facial_angles"]),
                    "FPS": rdict["FPS"]
                }, f, indent=4)

    else: # train
        if args.checkpoint:
            ela.load_parsed_data()
        else:
            ela.load_dataset_DMD(args.path, parse=(not args.checkpoint))
        ela.save_parsed_data()
        ela.fit()
    """