from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import scipy.signal as sps
from scipy.spatial.transform import Rotation
#import scikit

import pickle
import argparse
import glob

from trackparams import TrackParams
from utils_external.vanilla import LoopStats, update_ui
from utils_external.cv import plot_lines
#from utils_external.math import metrics_fpr # see https://github.com/ma4096/utils or just comment out all mentions of this module (its never critical, just ui/nice to have)
#from utils.mediapipe_face_landmarks import MP_Face_Landmarks as MPFL
try:
    from .utils.MP_util import * # utilities for drawing, copied from the official tutorial (LINK) and a lot of other functions
    from .utils.DMD import Openlabel
    from .utils.utils import to_time_series, metrics_fpr
    from .Blink import Blink
    from .BlinkKNN import BlinkDetector
except:
    from utils.MP_util import *
    from utils.DMD import Openlabel
    from utils.utils import to_time_series, metrics_fpr
    from Blink import Blink
    from BlinkKNN import BlinkDetector

class ELAblink:
    """ This is the official full implementation of ELAblink """

    def __init__(self, mediapipe_model_path=None, blink_model_path=None, correction_model_path=None):
        self.dir = os.path.dirname(os.path.realpath(__file__))

        self.DEFAULT_ELA = 85
        self.DEFAULT_MLA = 5
        self.DEFAULT_EL_to_fh = 70
        self.seq_length = 8
        self.test_size = 0.25

        self.X, self.X2, self.X3, self.y = [], [], [], []

        if mediapipe_model_path in [None, ""]:
            mediapipe_model_path = os.path.join(self.dir, "models/face_landmarker_v2_with_blendshapes.task")
        if blink_model_path in [None, ""]:
            blink_model_path = os.path.join(self.dir, "models/blink_svm_model.pkl")
        if correction_model_path in [None, ""]:
            correction_model_path = os.path.join(self.dir, "models/correctionKNR.pkl")
            #print(correction_model_path)    

        with open(blink_model_path, "rb") as f:
            self.blink_model = pickle.load(f)

        #print(correction_model_path)
        with open(correction_model_path, "rb") as f:
            self.correction_model = pickle.load(f)

        print(self.correction_model)

        # init of the mediapipe detector
        base_options = python.BaseOptions(model_asset_path=mediapipe_model_path)
        options = vision.FaceLandmarkerOptions(base_options=base_options, output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1)
        self.mp_detector = vision.FaceLandmarker.create_from_options(options)

    def post_process(self, indict):
        """ Get blinks and blink metrics based on video inference results """
        bd = BlinkDetector(indict["ELA_corrected_filtered"], indict["FPS"])

        

        bd.classify_dif_peaks()
        bd.get_blinks()
        windows = bd.get_windows()


    def infer_video(self, cap, config={
        "filter": lambda sig: sps.savgol_filter(sig, 15, 4),
        "show": False,
        "train_mode": False,
        "checkpoint_mode": False,
        "offline_mode": False,
        "end_after": -1
    }):
        """ Refactor of infer_video(_old) for more precise code """
        # 1. get metadata
        file = cap
        if type(cap) == str or type(cap) == int: # file or 0 for camera
            cap = int(cap) if cap == "0" else cap
            cap = cv2.VideoCapture(cap)

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if config["end_after"] != -1 else config["end_after"]

        if config["checkpoint_mode"]:
            return total_frames

        # 2. setup outputs
        frame_data = {
            "ELA_right": None,
            "ELA_left": None,
            "ELA_mixed": None,
            "ELA_corrected": None,
            "facial_angles": None,
            "detection_results": None,
            "blink": False,
            "ELA_corrected_filtered": None
        }
        #video_data = pd.DataFrame(columns=frame_data.keys())
        video_data = []

        # 3. setup main loop
        LS = LoopStats(total=total_frames, timewave=True) if total_frames != -1 else LoopStats()
        if type(file) == int: # webcam
            LS = LoopStats()
        frame_number = 0
        print("Entering main loop...")
        while frame_number != total_frames:

            # 3.1 get image
            ret, frame = cap.read()
            if not ret:
                break

            # 3.2 setup this loops output
            data = frame_data.copy()

            # 3.3 process the frame and merge with dict
            data |= self.process_frame(frame)

            # 3.4 if only in training/offline: dont go on to actually infer the blink state
            if config["train_mode"] or config["offline_mode"]:
                video_data.append(data)
                continue

            # INFER BLINK HERE if doing it online

            # 3.x add to main dataframe
            video_data.append(data)

            # 3.x update the UI
            LS.loop_update_stats()
            if config["show"]:
                frame = self.annotate_frame(frame, video_data)
                cv2.imshow("Video", frame)

                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break

            #print(frame_number, video_data.shape[0], df.shape[0], df)
            frame_number += 1

        # 4. apply the filter to the corrected ELA data
        video_data_df = pd.DataFrame(video_data)

        video_data_df["ELA_corrected_filtered"] = list(config["filter"](video_data_df["ELA_corrected"]))

        #print("") # add a newline
        return video_data_df.to_dict(orient="list") | {"fps": fps, "total_frames": total_frames}
        #return video_data.to_dict(orient="list") | {"fps": fps, "total_frames": total_frames}


    def infer_video_old(self, cap, show=False, train_mode=False, checkpoint_mode=False, end_after=-1):
        """ Do the full inference on a video/cv2.VideoCapture object (camera) """
        #%% Video inference
        file = cap
        if type(cap) == str or type(cap) == int: # file or 0 for camera
            cap = cv2.VideoCapture(cap)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        print("FPS:", fps)
        
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if end_after != -1:
            total_frames = end_after
        print("total frames:", total_frames)

        if checkpoint_mode:
            return total_frames

        ELAs_left, ELAs_right, ELAs_mixed, ELAs_corrected = [], [], [], []
        EL_to_fh_left, EL_to_fh_right, EL_to_fh_mixed = [], [], []
        blinks = []
        EL_to_fh_lower = []
        facial_angles = []

        window = 10
        last_blink_window = [-10000] # tracker of the blink event window ()
        active_blink = False
        blinks_local_times = [] # array to track the x-axis of each blink
        blinks_adapted_curves = []
        t_closing, t_closed, t_opening, t_ends, t_detection = [], [], [], [0], []

        print(total_frames)
        LS = LoopStats(total=total_frames, timewave=True) if total_frames != -1 else LoopStats()
        frame_number = 0
        while frame_number != end_after:
            ret, frame = cap.read()
            if not ret: 
                #print(f"File {file} finished.")
                break
            frame_number += 1

            ELA_left, ELA_right, rdict = self.process_frame(frame)


            ELAs_left.append(ELA_left)
            ELAs_right.append(ELA_right)
            ELAs_mixed.append((ELA_left+ELA_right)/2)
            ELAs_corrected.append(rdict["ELA_corrected"])

            EL_to_fh_mixed.append(rdict["EL_to_fh_mixed"])
            EL_to_fh_lower.append(rdict["EL_to_fh_lower"])

            facial_angles.append(rdict["facial_angles"])

            if train_mode:
                LS.loop_update_stats()
                continue
            # everything after here only happens when not "train":


            #%% Determine blink state
            blink = 0
            if len(blinks) > max(self.seq_length, 13):

                ELAs_mixed_sg = sps.savgol_filter(ELAs_mixed[-min(100,len(ELAs_mixed)):], 13, 5)
                EL_mixed_sg = sps.savgol_filter(EL_to_fh_mixed[-min(100,len(EL_to_fh_mixed)):], 13, 5)
                EL_lower_sg  = sps.savgol_filter(EL_to_fh_mixed[-min(100,len(EL_to_fh_lower)):], 13, 5)
                
                #X = np.array(list(ELAs_mixed_sg)[-self.seq_length:] + list(EL_mixed_sg[-self.seq_length:]) + list(EL_lower_sg[-self.seq_length:]))
                #X = np.array(list(ELAs_mixed_sg)[-self.seq_length:])/max(ELAs_mixed_sg)
                X = np.array(ELAs_corrected)[-self.seq_length:]

                blink = int(self.blink_model.predict([X])[0])
                
                #update_ui(str(ELAs_mixed[-self.seq_length:]))
            blinks.append(blink)

            # check if a blink event is over
            # if true, start tracker of window frames
            if len(blinks) > 2*window:
                if not bool(blinks[-1]) and bool(blinks[-2]):
                    # event is over
                    active_blink = False
                elif bool(blinks[-1]) and not bool(blinks[-2]):
                    # event starts
                    active_blink = True
                    if frame_number-1-window > last_blink_window[-1]:
                        # this is a new event, else it is just a continuation of the old
                        t_detection.append((last_blink_window[-1]-last_blink_window[0])/fps)
                        last_blink_window = []
                        #t_ends.append((frame_number-1)/fps)

            if active_blink:
                last_blink_window.append(frame_number-1)
            else: # test, if the old event is exactly windows frames ago
                if frame_number-1-window == last_blink_window[-1]:
                    ar = ELAs_mixed[last_blink_window[0]-window:last_blink_window[-1]+window]
                    #print(ar)
                    bl = Blink(ar, fps, window=window)
                    if not bl.reject:
                        blinks_local_times.append(bl.get_centered_times())
                        blinks_adapted_curves.append(bl.elas)
                        tcg, tcd, top = bl.find_times()
                        #print("Last blink timings:", tcg, tcd, top)
                        t_closing.append(tcg)
                        t_closed.append(tcd)
                        t_opening.append(top)

                        t_ends.append((frame_number-1)/fps)
                    else:
                        #print("Blink was rejected")
                        pass
            #%% End of old blink detection

            if not show:
                LS.loop_update_stats()
            #update_ui(f"Blink: {blink}, left: {ELA_left:.2f}, right: {ELA_right:.2f}")

            if show:
                frame = self.annotate_frame(frame, ELAs_left, ELAs_right, ELAs_corrected, blinks, rdict["detection_result"])
                cv2.imshow("Video", frame)

                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break

        if show and False: # currently deactivated
            print(f"Plotting a total of {len(blinks_adapted_curves)} blinking events...")
            for x,y in zip(blinks_local_times, blinks_adapted_curves):
                plt.plot(x,y)
            plt.show()

        # in the loop, only calc for the last 100 datapoints. But for return, get all datapoints.
        ELAs_mixed_sg_full = sps.savgol_filter(ELAs_mixed, 13, 7)
        rdict = {
            "blink_local_times": blinks_local_times,
            "blinks_adapted_curves": blinks_adapted_curves,
            "t_closed": t_closed,
            "t_closing": t_closing,
            "t_opening": t_opening,
            "t_ete": np.diff(t_ends), # not currently implemented: end-to-end
            "t_detection": t_detection,
            "len": len(t_closed),
            "sg_filtered": ELAs_mixed_sg_full,
            "fh_sg_filtered": sps.savgol_filter(EL_to_fh_mixed, 13, 7),
            "fh2_sg_filtered": sps.savgol_filter(EL_to_fh_mixed, 13, 7),
            "facial_angles": facial_angles,
            "FPS": fps,
            "ELAs_corrected": ELAs_corrected
        }
        #return ELAs_mixed_sg_full, blinks, rdict
        return ELAs_mixed, blinks, rdict

    #%% Frame processing
    def process_frame(self, frame):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = self.mp_detector.detect(image)

        success = detection_success(detection_result)
        if success:
            # for error correction: get the face rotation and reduce it to a minimal feature set (3x3 matrix -> 3 angles). Dont use translation info.
            facial_rotation_matrix = detection_result.facial_transformation_matrixes[0][0:3, 0:3]
            facial_angles = Rotation.from_matrix(facial_rotation_matrix).as_euler("xyz")

            # configured for mediapipe
            left_upper, left_lower = get_xyz(detection_result, MP_Face_Landmarks.LEFT_UPPER_EYE_LID), get_xyz(detection_result, MP_Face_Landmarks.LEFT_LOWER_EYE_LID)
            right_upper, right_lower = get_xyz(detection_result, MP_Face_Landmarks.RIGHT_UPPER_EYE_LID), get_xyz(detection_result, MP_Face_Landmarks.RIGHT_LOWER_EYE_LID)

            # get ELA
            ELA_left, ELA_right = self.get_both_ELA(left_upper, left_lower, right_upper, right_lower)

            #forehead = get_xyz(detection_result, MP_Face_Landmarks.FOREHEAD)
            #EL_to_fh_left = self.get_angle(left_upper, forehead)
            #EL_to_fh_right = self.get_angle(right_upper, forehead, reverse_first=True)
            #EL_to_fh_lower = (self.get_angle(left_lower, forehead) + self.get_angle(right_lower, forehead))/2
        else:
            ELA_left, ELA_right = self.DEFAULT_ELA, self.DEFAULT_ELA
            #EL_to_fh_left, EL_to_fh_right = self.DEFAULT_EL_to_fh, self.DEFAULT_EL_to_fh
            #EL_to_fh_lower = 90
            facial_angles = np.array([0, 0, 0])
        
        # get the corrected ELA (see paper/error_correction)
        ELA_mixed = (ELA_left + ELA_right)/2
        ELA_corrected = self.correction_model.predict([[ELA_mixed, *facial_angles.tolist()]])[0]

        #print(ELA_corrected)
        
        rdict = {
            "detection_result": detection_result,
            "ELA_left": ELA_left,
            "ELA_right": ELA_right,
            "ELA_mixed": ELA_mixed,
            #"EL_to_fh_left": EL_to_fh_left,
            #"EL_to_fh_right": EL_to_fh_right,
            #"EL_to_fh_mixed": ELA_mixed,
            #"EL_to_fh_lower": EL_to_fh_lower,
            "facial_angles": facial_angles.tolist(), # for serializing to json
            "ELA_corrected": ELA_corrected
        }
        return rdict
        #return ELA_left, ELA_right, rdict

    def get_3D_plane(self, coords, ax=None, noplot=True, reverse=False):
        """ Find the plane best fitting the landmarks in 3D. Pass a list of landmarks x,y,z coordinates (from get_xyz)"""
        mean = np.mean(coords, axis=0) # stuetzvektor of plane
        normed = coords - mean
        #print(mean, normed)

        svd = np.linalg.svd(normed.T)
        #print(svd)
        left = svd[0]
        #print(left, left.shape, normed.shape)
        #print("n:", left[:,-1])
        n = left[:,-1]
         
        # check the direction of n
        l1,l2 = normed[0,:], normed[1,:]
        n_test = np.cross(l1, l2)
        sgn = np.dot(n, n_test)
        #print(sgn, n, n_test)
        if sgn < 0:
            n = -n


        if not noplot:
            if ax==None:
                fig = plt.figure()
                ax = fig.add_subplot(111, projection="3d")
                ax.set_aspect('equal')
            ax.scatter3D(coords[:,0], coords[:,1], coords[:,2])

            # plot plane
            x, y = np.meshgrid(np.arange(0,1,0.5), np.arange(0,1,0.5))
            print(x, y)
            print(n)
            z = (np.dot(mean, n) - n[0]*x - n[1]*y)/n[2]
            print(z)
            #ax.plot_surface(x, y, z)
            
            #endn = mean+0.01*n
            #ax.plot3D([mean[0], endn[0]], [mean[1], endn[1]], [mean[2], endn[2]])

        #print(n)
        n = -n if reverse else n
        return n, mean, ax

    def get_both_ELA(self, left_upper, left_lower, right_upper, right_lower):
        """ Get a 3D plane for each eyelid and compute the angle in deg for each eye """

        angle_left = self.get_angle(left_upper, left_lower)
        angle_right = self.get_angle(right_upper, right_lower)

        return angle_left, angle_right

    def get_angle(self, top, bottom, reverse_first=False):
        n_t, _, _ = self.get_3D_plane(top, noplot=True, reverse=reverse_first)
        n_b, _, _ = self.get_3D_plane(bottom, noplot=True)

        return np.arccos(np.dot(n_t, n_b))*180/np.pi

    #def annotate_frame(self, frame, ELAs_left, ELAs_right, ELA_corrected, blinks, detection_result):
    def annotate_frame(self, frame, config):
        #detection_result = config["detection_result"][-1]
        detection_result = config[-1]["detection_result"]
        frame = draw_landmarks_on_image(frame, detection_result)
        # plotting elas and blinks after roughly one second
        #if len(config["ELA_left"]) > 30:
        if len(config) > 30:
            config = pd.DataFrame(config).to_dict(orient="list")
            rdict = {
                "ELAs_left": config["ELA_left"],#ELAs_left,
                "ELAs_right": config["ELA_right"],
                "blinks": config["blink"],
                "ELA_corrected": config["ELA_corrected"]
            }
            frame = plot_lines(frame, rdict, corner=(10,50), individual_scale={"blinks": 100})

        return frame

    #%% Training
    def load_dataset_DMD(self, path, parse=True):
        """ Pass a directory with videos and annotations, infer and add it to the stored data self.X and self.y
        
        The directory must contain an annotation file (*.json) for every video (*.mp4) with the same name
        """
        self.end_frames = [0]
        if not parse:
            self.y = []
            self.end_frames = [0]
        # find files
        pattern_video = os.path.join(path, "*.mp4")
        videos = glob.glob(pattern_video)
        print(f"Found videos in {pattern_video}:", videos)
        for video in videos:
            print(f"Loading {video}...")

            annotationfile = video[:-4] + ".json"
            ol = Openlabel(annotationfile)

            video_y = ol.get_blink_bool()
            #video_y = ol.get_action_bool("eyes_state/close")
            #video_y = np.logical_or(ol.get_action_bool("Yawning without hand"), ol.get_action_bool("Yawning with hand"))

            if parse:
                x, _, rdict = self.infer_video(video, train_mode=True, checkpoint_mode=False)

                print("") # new line to exit the LS from infer_video
                used_entries = min(len(list(x)), video_y.shape[0])
                print("used entries:", used_entries)

                self.X += list(rdict["ELAs_corrected"])[:used_entries]
                #self.X += list(x)[:used_entries]
                #self.X += list(rdict["sg_filtered"])[:used_entries]
                #self.X2 += list(rdict["fh_sg_filtered"])[:used_entries]
                #self.X3 += list(rdict["fh2_sg_filtered"])[:used_entries]
            else:
                total_video_frames = self.infer_video(video, checkpoint_mode=True)
                used_entries = min(total_video_frames, video_y.shape[0])
            self.y += video_y.tolist()[:int(used_entries)]
            self.end_frames.append(self.end_frames[-1] + int(used_entries))
            #print(self.y[:100])

    def save_parsed_data(self, path=None):
        if path==None:
            path = os.path.join(self.dir, "models/training_data_checkpoint.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "X": self.X, 
                #"X2": self.X2,
                #"X3": self.X3,
                "y": self.y, 
                "end_frames": self.end_frames
                }, f)

    def load_parsed_data(self, path=None):
        if path==None:
            path = os.path.join(self.dir, "models/training_data_checkpoint.pkl")
        with open(path, "rb") as f:
            d = pickle.load(f)
            #self.X, self.X2, self.X3, self.y, self.end_frames = d["X"], d["X2"], d["X3"], d["y"], d["end_frames"]
            self.X, self.y, self.end_frames = d["X"], d["y"], d["end_frames"]
            print(f"Loaded {len(self.X)} entries from {path}")

    def fit(self, save=True, params={"seq_length": 5, "shift": 0, "test_size": 0.25}):
        """ Train a svm classifier to the previously loaded dataset data and save as models/blink_svm_model_new.pkl """

        # save parsed data to a pickle file
        self.save_parsed_data()

        clf = svm.SVC()

        # prepare data according to fit params
        X1 = []
        X2 = []
        X3 = []
        for start, end in zip(self.end_frames[:-1], self.end_frames[1:]):
            # dont mix videos
            X1 += to_time_series(self.X[start:end], params["seq_length"]).tolist()
            #X2 += to_time_series(self.X2[start:end], params["seq_length"]).tolist()
            #X3 += to_time_series(self.X3[start:end], params["seq_length"]).tolist()
        #X = np.hstack((X1, X2, X3))
        X = np.array(X1)#/np.array(X1).max(axis=1).reshape((len(X1),1))
        y = self.y[params["shift"]:] + [self.y[-1]]*params["shift"]
        #plt.plot(y[1000:2000])
        #plt.plot(self.y[1000:2000])
        #plt.show()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=params["test_size"], random_state=42)

        print(f"Training shape: {len(X_train)}, testing shape: {len(X_test)}")

        clf.fit(X_train, y_train)

        test = clf.predict(X_test)
        #print(np.logical_and(test, y_test).tolist())
        accuracy = accuracy_score(test, y_test)
        f, p, r = metrics_fpr(test, y_test)
        print(f"f1: {f}, p: {p}, r: {r}")
        print(f"Accuracy: {accuracy}, now saving the model...")

        if save:
            with open(os.path.join(self.dir, "models/blink_svm_model_new.pkl"), "wb") as file:
                pickle.dump(clf, file)

            print("Model saved.")
        return accuracy, f, p, r


if __name__=="__main__":
    ela = ELAblink()
    #ela.infer_video("./datasets/3.mp4", show=True)
    ela.infer_video(0, show=True)