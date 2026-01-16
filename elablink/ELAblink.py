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
from scipy.ndimage import gaussian_filter1d
#import scikit

import pickle
import argparse
import glob
import json

from trackparams import TrackParams
from utils_external.vanilla import LoopStats, update_ui
from utils_external.cv import plot_lines
#from utils_external.math import metrics_fpr # see https://github.com/ma4096/utils or just comment out all mentions of this module (its never critical, just ui/nice to have)
#from utils.mediapipe_face_landmarks import MP_Face_Landmarks as MPFL
try:
    from .utils.MP_util import * # utilities for drawing, copied from the official tutorial (LINK) and a lot of other functions
    from .utils.DMD import Openlabel
    from .utils.utils import to_time_series, metrics_fpr, avg_sigmoid
    from .Blink2 import Blink
    from .BlinkKNN import BlinkDetector, StepBlinkDetector
except:
    from utils.MP_util import *
    from utils.DMD import Openlabel
    from utils.utils import to_time_series, metrics_fpr, avg_sigmoid
    from Blink2 import Blink
    from BlinkKNN import BlinkDetector, StepBlinkDetector

class ELAblink:
    """ This is the official full implementation of ELAblink """

    version = "0.1"

    def __init__(self, mediapipe_model_path=None, blink_model_path=None, correction_model_path=None):
        self.dir = os.path.dirname(os.path.realpath(__file__))

        self.DEFAULT_ELA = np.nan # nan values get linearly interpolated when filtering / preparing for further use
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
            correction_model_path = os.path.join(self.dir, "models/correctionLR.pkl")
            #print(correction_model_path)    

        with open(blink_model_path, "rb") as f:
            self.blink_model = pickle.load(f)

        #print(correction_model_path)
        with open(correction_model_path, "rb") as f:
            self.correction_model = pickle.load(f)

        #print(self.correction_model)

        # init of the mediapipe detector
        base_options = python.BaseOptions(
                model_asset_path=mediapipe_model_path,
                delegate=python.BaseOptions.Delegate.CPU, # GPU

                )
        options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
                num_faces=1)
        self.mp_detector = vision.FaceLandmarker.create_from_options(options)

        #print("DETECT VARNAMES:", self.mp_detector.detect.__code__.co_varnames)
        #print("DETECT DOC:", self.mp_detector.detect.__doc__)
        #print("OPT VARNAMES:", vision.FaceLandmarkerOptions.__code__.co_varnames)
        #print("OPT DOC:", vision.FaceLandmarkerOptions.__doc__)

        print("\nELAblink v" + self.version + " initiated.\n")

    def post_process(self, indict, ax=None, show=True, typ="step"):
        """ Get blinks and blink metrics based on video inference results 
        
        :param optional|str typ: select if the blinks should be detected by a single k-Means ("single") or step wise (multiple k-Means with shifting windows, "step").
        """
        if ax == None:
            fig, axes = plt.subplots(2,1, sharex=True)

        if not show:
            axes=[None, None]
            fig = None
            plt.close()

        if typ == "single":
            print(indict.keys())
            bd = BlinkDetector(indict["ELA_corrected_filtered"], indict["fps"])


            bd.classify_dif_peaks(ax=ax)
            bd.get_blinks(ax=None)
            windows = bd.get_windows(ax=None)
        
        elif typ == "step":
            include = int(indict["fps"]*120)
            step = int(indict["fps"]*90)
            sbd = StepBlinkDetector(step, include, fps=indict["fps"], ela=indict["ELA_corrected_filtered"])

            sbd.bulk_check_blinks(axes=axes)
            windows = sbd.merge_windows(overlap="last").to_dict("records")

        windows_rdict = []
        #windows = [] # debug: disable the loop
        last_window = {"max_start": 0}
        for window in windows:
            if len(window["window"]) == 0:
                print("Empty blink window found:", window)
                continue
            bl = Blink(window["window"], indict["fps"], window["closing"], window["opening"], window["max_start"], prev_blink_frame=last_window["max_start"], perclos=window["perclos"])

            last_window = window.copy()
            windows_rdict.append(bl.find_times(ax=None) | {"fps": indict["fps"]})

        #plt.legend()
        if show:
            fig.set_size_inches(4,8)
            plt.show()

        return windows_rdict

    def infer_video(self, cap, config={
        "filter": lambda sig: gaussian_filter1d(sig, sigma=1),#sps.savgol_filter(sig, 15, 4),
        "show": False,
        "train_mode": False,
        "checkpoint_mode": False,
        "offline_mode": False,
        "end_after": -1,
        "video_savepath": None
    }):
        """ Refactor of infer_video_old for more precise code """
        # 1. get/setup metadata
        file = cap
        if type(cap) == str or type(cap) == int: # file or 0 for camera
            cap = int(cap) if cap == "0" else cap
            cap = cv2.VideoCapture(cap)

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if config["end_after"] == -1 else config["end_after"]

        if config["filter"] == "auto":
            # adapt the filter according to the framerate: at higher fps/temporal resolution, we want to use more datapoints.
            config["filter"] = lambda sig: gaussian_filter1d(sig, sigma=fps/30)

        if config["checkpoint_mode"]:
            return total_frames

        # 2. setup outputs
        frame_data = {
            "ELA_right": None,
            "ELA_left": None,
            "ELA_mixed": None,
            "ELA_corrected": None,
            "facial_angles": None,
            "detection_result": None,
            "blink": False,
            "ELA_corrected_filtered": None,
            "face_width": None, # difference in 2D coordinates of the outermost landmarks
        }
        video_data = []

        if config["video_savepath"] != None:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            fourcc = cv2.VideoWriter_fourcc(*'MP4V')
            video_out = cv2.VideoWriter(config["video_savepath"], fourcc, fps, (width, height))

        # 3. setup main loop
        LS = LoopStats(total=total_frames, timewave=True) if total_frames != -1 else LoopStats()
        if type(file) == int: # webcam
            LS = LoopStats()
        frame_number = 0

        shape = 0
        print("Entering main loop...")
        while frame_number != total_frames:
            # for UTA RLDD 0-41, this does not hold? frame_number never reaches total_frames.

            # 3.1 get image
            ret, frame = cap.read()
            if not ret:
                break

            shape = frame.shape[:2]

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

                if config["video_savepath"] != None:
                    video_out.write(frame)

                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break

            #print(frame_number, video_data.shape[0], df.shape[0], df)
            frame_number += 1   


        if config["video_savepath"] != None:
            video_out.release()
        cap.release()
        cv2.destroyAllWindows()

        video_data_df = pd.DataFrame(video_data)

        # 4. unify data: replace nan (non-detections) with linear interpolations
        # TODO: refactor this into method or mapping on the df?
        y = video_data_df["ELA_mixed"].to_numpy()
        nans = np.isnan(y)
        # add a row to track detections
        video_data_df["not_detected"] = nans.copy()
        # get the detection ratio as a measure of how much many frames had detections
        detection_ratio = 1 - len(nans[nans])/video_data_df.shape[0]
        if nans.any():
            # recalculate all ELA_corrected values by linearly interpolating
            x = lambda z: z.nonzero()[0]
            y[nans] = np.interp(x(nans), x(~nans), y[~nans])
            #print(y)
            video_data_df["ELA_mixed"] = y

            # perform the same interpolation on the facial angles.
            # they first need to be extracted from the df, interpolated and repackaged
            # reuses x from above
            angles = np.array(video_data_df["facial_angles"].values.tolist())
            for angle in range(3): # iterate over columns
                y = angles[:,angle]
                nans = np.isnan(y)
                y[nans] = np.interp(x(nans), x(~nans), y[~nans])
                angles[:,angle] = y
            video_data_df["facial_angles"] = angles.tolist()

            # also for face width
            y = video_data_df["face_width"].to_numpy()
            nans = np.isnan(y)
            y[nans] = np.interp(x(nans), x(~nans), y[~nans])
            #print(y)
            video_data_df["face_width"] = y

        print("\nDETECTION RATIO:", detection_ratio)

        # 5. perform correction of data CURRENTLY DISABLED
        # see paper/benchmarks/error_correction.ipynb
        """X0 = np.vstack((video_data_df["ELA_mixed"].to_numpy(), np.array(video_data_df["facial_angles"].to_list()).T, video_data_df["face_width"].to_numpy())).T
        print(X0.dtype)
        X = np.hstack((X0, X0**2, X0**3, X0**4))
        coef = [ 
            2.65108988e+00, 9.37272789e+00, 1.82608762e+00,-1.89553780e+01,
            1.60200763e+05,-1.28499718e-01, 7.41528819e+02, 7.51899348e+02,
            1.42832526e+02,-2.67304241e+05, 2.82029348e-03,-6.72646659e+00,
            -3.32279118e+01, 3.49528873e+02, 2.00283362e+05, -1.82906145e-05,
            1.12936915e+02, 9.19857484e+01,-2.74500982e+03, -5.62602998e+04]
        


        video_data_df["ELA_corrected"] = list(X @ np.array(coef).T - 36924)"""
        #video_data_df["ELA_corrected"][video_data_df["ELA_corrected"] < 0] = 0
        video_data_df["ELA_corrected"] = video_data_df["ELA_mixed"]

        # 6. apply the filter to the corrected ELA data
        video_data_df["ELA_corrected_filtered"] = list(config["filter"](video_data_df["ELA_corrected"]))

        # 7. build the output dictionary with meta data
        rdict = video_data_df.to_dict(orient="list") | {"fps": fps, "total_frames": total_frames, "image_size": shape, "detection_ratio": detection_ratio}
   
        print("") # add a newline
        return rdict

    # Frame processing
    def process_frame(self, frame, corners=False):
        # get the frame size, needed for conversion of landmark coordinates
        h, w, _ = frame.shape
        fs = [h,w]

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = self.mp_detector.detect(image)

        success = detection_success(detection_result)
        if success:
            # for error correction: get the face rotation and reduce it to a minimal feature set (3x3 matrix -> 3 angles). Dont use translation info.
            facial_rotation_matrix = detection_result.facial_transformation_matrixes[0][0:3, 0:3]
            facial_angles = Rotation.from_matrix(facial_rotation_matrix).as_euler("xyz")

            #print(facial_angles)

            # get the width of the face to pass to the 
            face_width = get_face_width(detection_result, fs)

            # configured for mediapipe
            if not corners:
                left_upper = get_xyz(detection_result, MP_Face_Landmarks.LEFT_UPPER_EYE_LID, fs, face_width=face_width)
                left_lower = get_xyz(detection_result, MP_Face_Landmarks.LEFT_LOWER_EYE_LID, fs, face_width=face_width)
                right_upper = get_xyz(detection_result, MP_Face_Landmarks.RIGHT_UPPER_EYE_LID, fs, face_width=face_width)
                right_lower = get_xyz(detection_result, MP_Face_Landmarks.RIGHT_LOWER_EYE_LID, fs, face_width=face_width)
            else:
                left_upper = get_xyz(detection_result, MP_Face_Landmarks.LEFT_UPPER_EYE_LID_WITH_CORNERS, fs, face_width=face_width)
                left_lower = get_xyz(detection_result, MP_Face_Landmarks.LEFT_LOWER_EYE_LID_WITH_CORNERS, fs, face_width=face_width)
                right_upper = get_xyz(detection_result, MP_Face_Landmarks.RIGHT_UPPER_EYE_LID_WITH_CORNERS, fs, face_width=face_width)
                right_lower = get_xyz(detection_result, MP_Face_Landmarks.RIGHT_LOWER_EYE_LID_WITH_CORNERS, fs, face_width=face_width)

            # get ELA
            #print(left_upper)
            ELA_left, ELA_right = self.get_both_ELA(left_upper, left_lower, right_upper, right_lower)

            #forehead = get_xyz(detection_result, MP_Face_Landmarks.FOREHEAD)
            #EL_to_fh_left = self.get_angle(left_upper, forehead)
            #EL_to_fh_right = self.get_angle(right_upper, forehead, reverse_first=True)
            #EL_to_fh_lower = (self.get_angle(left_lower, forehead) + self.get_angle(right_lower, forehead))/2
        else:
            ELA_left, ELA_right = self.DEFAULT_ELA, self.DEFAULT_ELA
            #EL_to_fh_left, EL_to_fh_right = self.DEFAULT_EL_to_fh, self.DEFAULT_EL_to_fh
            #EL_to_fh_lower = 90
            facial_angles = np.array([np.nan, np.nan, np.nan])
            face_width = np.nan
        
        # mix the left and right ELA: sigmoid weights based on horizontal angle of the face (index 1)
        ELA_mixed = avg_sigmoid(ELA_left, ELA_right, facial_angles[1], w=15)
        #ELA_mixed = (ELA_left + ELA_right)/2
        
        X_row = np.array([ELA_mixed, *facial_angles.tolist()])
        if np.isnan(X_row).any() or True: # currently disable real correction
            ELA_corrected = np.nan
        else: # currently disabled
            ELA_corrected = self.correction_model.predict([X_row])[0]
        
        #print(ELA_mixed, ELA_corrected)
        rdict = {
            "detection_result": detection_result,
            "ELA_left": ELA_left,
            "ELA_right": ELA_right,
            "ELA_mixed": ELA_mixed, # this is ELA_raw
            "facial_angles": facial_angles.tolist(), # for serializing to json
            "ELA_corrected": ELA_corrected,
            "X_row": X_row,
            "face_width": face_width
        }
        return rdict
        #return ELA_left, ELA_right, rdict

    def get_3D_plane(self, coords, ax=None, noplot=True, reverse=False):
        """ Find the plane best fitting the landmarks in 3D. Pass a list of landmarks x,y,z coordinates (from get_xyz)"""
        
        ########### RESCALED Z AXIS ###########################
        # This is only important for implementation with the MediaPipe Facial Landmark detector, as it seems to have significant error. 
        # moved to MP_utils.get_xyz()
        # Also rescaled y-axis due to aspect ratio
        #######################################################

        mean = np.mean(coords, axis=0) # centroid of plane
        normed = coords - mean # remove centroid -> mean of normed is 0

        # get normal vector of best fitting plane
        svd = np.linalg.svd(normed.T)
        left = svd[0]
        n = left[:,-1]
         
        # check the direction of n
        l1,l2 = normed[0,:], normed[1,:]
        n_test = np.cross(l1, l2)
        sgn = np.dot(n, n_test)
        if sgn < 0:
            n = -n

        if not noplot:
            if ax==None:
                fig = plt.figure()
                ax = fig.add_subplot(111, projection="3d")
                ax.set_aspect('equal')
            ax.scatter3D(coords[:,0], coords[:,1], coords[:,2])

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

    def annotate_frame(self, frame, config):
        detection_result = config[-1]["detection_result"]
        frame = draw_landmarks_on_image(frame, detection_result)
        # plotting elas and blinks after roughly one second
        #if len(config["ELA_left"]) > 30:
        if True:#len(config) > 30:
            config = pd.DataFrame(config).to_dict(orient="list")
            rdict = {
                "ELA_left": config["ELA_left"],#ELAs_left,
                "ELA_right": config["ELA_right"],
                #"blinks": config["blink"],
                #"ELA_corrected": config["ELA_corrected"]
            }
            frame = plot_lines(frame, rdict, corner=(10,50))#, individual_scale={"blinks": 100})

        return frame

    def save_inference(self, path, rdict):
        with open(path, "w") as f:
            json.dump({
                "ELA_raw": list(rdict["ELA_mixed"]),
                "ELA_corrected": list(rdict["ELA_corrected"]),
                "ELA_corrected_filtered": list(rdict["ELA_corrected_filtered"]),
                "facial_angles": list(rdict["facial_angles"]),
                "face_width": list(rdict["face_width"]),
                "detected": list(rdict["not_detected"]),
                "FPS": rdict["fps"],
                "total_frames": rdict["total_frames"],
                "detection_ratio": rdict["detection_ratio"]
            }, f, indent=4)
        print("Inference result saved to " + str(path))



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

#%% Old main
if __name__=="__main__":
    ela = ELAblink()
    #ela.infer_video("./datasets/3.mp4", show=True)
    ela.infer_video(0, show=True)
