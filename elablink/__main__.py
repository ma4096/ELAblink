from ELAblink import ELAblink
from BlinkKNN import BlinkDetector
import argparse
import os
import glob
#import json

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as sps
from scipy.ndimage import gaussian_filter1d

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Use the ELAblink system/model on a video or camera")

    parser.add_argument("path", type=str, help="Path to the video/directory with videos or 0 for webcam, to dataset directory if in training mode (-t).")

    parser.add_argument("-d", "--display", action="store_true", help="Show the annotated output")
    parser.add_argument("-t", "--train", action="store_true", help="Train on a dataset. Pass the dataset directory as path.")
    parser.add_argument("-c", "--checkpoint", action="store_true", help="Load parsed datasets from the models/training_data_checkpoint.pkl file instead of reparsing them. Only reparses the target (ELAblink.py)")
    parser.add_argument("-e", "--end_after", type=int, default=-1, help="Video inference will end after that frame number.")
    parser.add_argument("-s", "--save", type=str, default="dontsave", help="Save the ELA for every frame to a json file (give the path)")
    parser.add_argument("-y", "--yes", action="store_true", help="Dont show plots after finishing the video/inference")
    parser.add_argument("-b", "--bulk", action="store_true", help="Perform inference on every video (.mp4, .mov, avi) in a directory passed to path and save results to files with the same name ending in '-inference.json'")
    parser.add_argument("-w", "--writevideo", type=str, help="Write the video with annotations to the path passed as mp4. Forces --display=True. Has no effect if --bulk mode.")

    # model selection
    parser.add_argument("--mpm", type=str, help="Path to the mediapipe model")
    parser.add_argument("--bm", type=str, help="Path to the blink detection model")
    parser.add_argument("--cm", type=str, help="Path to the correction model (currently unused)")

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
        "filter": "auto", #lambda sig: gaussian_filter1d(sig, sigma=1),#sps.savgol_filter(sig, 15, 4),
        "show": args.display,
        "train_mode": args.train,
        "checkpoint_mode": args.checkpoint,
        "offline_mode": False,
        "end_after": args.end_after,
        "video_savepath": args.writevideo
    }

    if args.bulk:
        config["video_savepath"] = None # otherwise, videos would just get overwritten each time. TODO: add option to also save bulk inferences.

    # force display if the video should be saved
    if config["video_savepath"] != None:
        config["show"] = True

    if os.path.isdir(args.path):
        if args.bulk:
            files = glob.glob(os.path.join(args.path, "*.mp4"))
            savefiles = [file.replace(".mp4", "-inference.json") for file in files]

            i, goal = 0, len(files)
            for file, save in zip(files, savefiles):
                rdict = ela.infer_video(file, config=config)
                ela.save_inference(save, rdict)
                
                i += 1
                print("Total progress:", i/goal*100, "%")
        else:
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
        print("Video inference done for: " + args.path)

        # plotting
        if not args.yes:
            # dont use time, use frames
            plt.plot(rdict["ELA_mixed"], label="ELA raw")
            plt.plot(rdict["ELA_corrected"], label="ELA corrected")
            plt.plot(rdict["ELA_corrected_filtered"], label="ELA cor fil")

            plt.legend()
            plt.show()

            # get and show blinks
            ela.post_process(rdict)

            if False:
                # experimental: plot the changes of x,y,z of an exemplary eyelid landmark over angle
                from utils.MP_util import get_xyz, get_face_width, MP_Face_Landmarks as MPFL
                dr = rdict["detection_result"]
                coords, coords2 = [], []
                #print(rdict.keys())
                centroids = []

                kp = [159, 145, 33, 133]
                for res in dr:
                    #print(res, dir(res))
                    if len(res.face_landmarks) > 0:
                        #print(dir(res))
                        #print("")
                        #print(dir(res.face_landmarks[0][0]))
                        #print(res.face_landmarks[0][0])
                        #print("")
                        #print(dir(res.facial_transformation_matrixes[0]))
                        #print(res.facial_transformation_matrixes)
                        

                        c = get_xyz(res, kp, rdict["image_size"],  debug=True)
                        #c2 = get_xyz(res, [463], rdict["image_size"], face_width=1000, debug=False)# a landmark on the upper left eyelid
                        coords.append(c.tolist())
                        coords2.append(get_face_width(res, rdict["image_size"]))
                        #break
                        centroids.append(np.mean(get_xyz(res, -1, rdict["image_size"]), axis=0))
                        #break
                    else:
                        coords.append([[np.nan, np.nan, np.nan]])
                        centroids.append([np.nan, np.nan, np.nan])
                        #coords2.append([[np.nan, np.nan, np.nan]])
                        coords.append(np.nan)
                
                coords = np.array(coords)
                coords2 = np.array(coords2)
                centroids = np.array(centroids)
                    #print(coords, coords.shape)
                for i in range(coords.shape[1]):
                    #plt.plot(coords[:,i,0], label="x-" + str(kp[i]))
                    #plt.plot(coords[:,i,1], label="y-" + str(kp[i]))
                    plt.plot(coords[:,i,2], label="z-" + str(kp[i]))
                plt.plot(coords2, label="width")
                plt.plot(np.array(rdict["ELA_mixed"])/100, "r:")
                plt.plot(np.array([60]*len(rdict["ELA_mixed"]))/100, "r--")
                #plt.plot(centroids[:,0], label="x-c")
                #plt.plot(centroids[:,1], label="y-c")
                #plt.plot(centroids[:,2], label="z-c")
                plt.legend()
                plt.show()
            

        if args.save != "dontsave":
            ela.save_inference(args.save, rdict)
