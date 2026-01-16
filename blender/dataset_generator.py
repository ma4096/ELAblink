""" This is the main file for creating a blinking dataset """
import bpy
import numpy as np
import argparse
import glob
import os
import json

from BlinkGenerator import BlinkGenerator
from BlenderInterface import BlenderInterface

class DatasetGenerator:

    def __init__(self, scenedir, outputdir):
        self.input = scenedir
        self.output = outputdir

        self.scenes = glob.glob(os.path.join(scenedir, "**/*.blend"), recursive=True)
        print("Found scenes:", self.scenes)

    def make_scenes(self, config={
        "fps": [30, 50], # framerates to iterate over
        "drowsy": 3, # how many videos with "drowsy" state to generate with each framerate
        "alert": 3, # how many videos with "alert" state to generate with each framerate
        "duration": 10 # each video will be ... seconds.
    }, directconfig={}):

        bg = BlinkGenerator()

        for file in self.scenes:
            n_videos = config["drowsy"] + config["alert"]

            constant_ela = [60]*n_videos if "constant_ela" not in config else config["constant_ela"]

            if "read" in config:
                replication_ela, replication_fps = self.load_infered_log(config["read"])
                
                directconfig["replication_ela"] = replication_ela
                directconfig["replication_fps"] = replication_fps
                #constant_ela = 

            for i in range(n_videos):
                state = "drowsy" if i < config["drowsy"] else "alert"
                # generate blinks
                x, y, rdict = bg.get_blink_sequence(config["duration"], state, configdict=directconfig)

                # only camera move
                if not "read" in config:
                    if "camera_only" in config and config["camera_only"]:
                        y = 0*x # remove blinks
                    if "constant_ela" in config:
                        y = 0*x + constant_ela[i]

                #print(y)
                #print(x)
                for fps in config["fps"]:
                    # get output name
                    parts = os.path.splitext(file)
                    basename = os.path.basename(parts[0])
                    if "forcename" in config:
                        basename = config["forcename"]
                    if "constant_ela" in config:
                        basename += "-ELA" + str(constant_ela[i])
                    outbase = basename + "-" + state + "-" + str(fps) + "-" + str(i)

                    # render and save
                    bi = BlenderInterface(file, self.output)
                    new_labels = bi.add_animation_and_render(x, y, outbase + ".mp4", fps=fps, offset=rdict["offset"], duration=x[-1], camera=rdict["camera"])

                    # save labels
                    labels = rdict["labels"] | new_labels
                    labels["FPS"] = fps

                    with open(os.path.join(self.output, outbase + ".json"), "w") as f:
                        json.dump(labels, f, indent=4)
                    # for testing
                    #break
                #break
            #break
                
    def load_infered_log(self, path):
        """ Reads a json-file and returns the ELA and FPS. Used for replicating blink patterns """
        log = {}
        prop = "ELA_raw"
        if path.endswith("-C"):
            prop = "ELA_corrected"
            path = path[:-2]

        with open(path, "r") as f:
            log = json.load(f)

        return log[prop], log["FPS"]
            




if __name__=="__main__":

    parser = argparse.ArgumentParser(description="Generate a dataset of videos of realistic blinks and labels.")
    parser.add_argument("INPUT_DIR", type=str, help="Directory where scenes can be found. Each blender scene must have an armature with 'EyeRotator[Top/Bottom].[L/R]' bones.")
    parser.add_argument("OUTPUT_DIR", type=str, help="Directory where output gets saved to (videos and annotations)")
    parser.add_argument("-r", "--read", type=str, help="Read the ELA from a saved json-file. Read the property ELA_raw, if the path ends with -C (e.g. dir/log.json-C), it uses the ELA_corrected property. Overwrites config.duration and config.constant_ela")
    parser.add_argument("-f", "--forcename", type=str, help="Sets the root of the video file name")

    args = parser.parse_args()

    dg = DatasetGenerator(args.INPUT_DIR, args.OUTPUT_DIR)

    # for creating the scanlines for error_correction.ipynb (angle_sweep2)
    n = 1#15 # ... scanlines
    n_ela = 1#11
    """
    config = {
        "fps": [15],#[30, 50], # framerates to iterate over
        "drowsy": 0, # how many videos with "drowsy" state to generate with each framerate
        "alert": n_ela,#1, # how many videos with "alert" state to generate with each framerate
        "duration": 10,#10,#n,#10, # each video will be ... seconds.
        "forcename": "frontal" if args.forcename == None else args.forcename, # "vertical" or "horizontal" for angle_sweep
        "camera_only": True,
        "constant_ela": [0],#[60]#np.linspace(0, 100, n_ela)#[0, 20, 40, 60, 80, 100]
    }
    direct = { # gets passed to the BlinkGenerator (also handles camera moves)
        "camera_times": [0, 10],#np.array([(i+0.1, i+1) for i in range(n)]).flatten(),#np.array([0, 1,1.1, 2,2.1, 3,3.1, 4,4.1, 5,5.1, 6,6.1, 7]),#np.array([0, 2, 4, 6, 8, 10]),
        "camera_dz": np.array([-0.3, 0.3]*n),
        "camera_dx": np.array([0, 0]),#np.array([(i, i) for i in np.linspace(-0.3, 0.3, n)]).flatten(),
        "noise": True
    }
    direct={
        "camera_times": [0, 10],
        "camera_dz": np.array([0, 0]),
        "camera_dx": np.array([0, 0])
    }"""

    # generation of data for fps analysis (stability of features)
    """config = {
        "fps": [5, 10, 15, 20, 25, 30, 40, 50, 60],
        "drowsy": 1,
        "alert": 1,
        "duration": 30,
        "forcename": "fps-sweep"
    }
    direct={}"""

    # generation of data for benchmark/ela_sweep
    """config = {
        "fps": [30],
        "alert": 1,
        "drowsy": 0,
        "duration": 5,
        "noise": False
    }
    direct = {}"""

    # generation of 2/2 videos for artificial drowsiness detection data
    """config = {
        "fps": [10, 30, 50],
        "alert": 2,
        "drowsy": 2,
        "duration": 180,
        "noise": True,
        "forcename": "synthetic-drowsiness-2",
    }
    direct = {}"""

    # generation of a nice video for showcasing the inference
    # CHANGED VIDEO RESOLUTION IN THE BLENDER SCENE FOR THIS! normal is 480x720, now 1080x1920
    config = {
        "fps": [30],
        "alert": 1,
        "drowsy": 0,
        "duration": 10,
        "noise": True,
        "forcename": "showcase"
    }
    direct = {}


    if args.forcename != None:
        config["forcename"] = args.forcename
    #print(direct)

    if args.read != None:
        #print(args)
        config["read"] = args.read

    #print(config)
    if len(direct.keys()) != 0:
        dg.make_scenes(config=config, directconfig=direct)
        pass
    else:
        dg.make_scenes(config=config)
        pass
    print("Finished.")

