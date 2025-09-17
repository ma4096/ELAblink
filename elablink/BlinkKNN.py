import numpy as np
from scipy import interpolate
import scipy.signal as sps
import matplotlib.pyplot as plt
import json

#from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
import scipy.signal as sps
#import matplotlib.pyplot as plt

class BlinkDetector:
    """ This class implements methods to find blinks in ELA data offline. Pass a 1D-array of ELA values paired with an FPS value.

    This only DETECTS blinks, analysis is done with classes provided in Blink2.py based on the cut signals from this step. 

    Maybe filter the signal beforehand.
    """

    def __init__(self, ela, fps, config={}):
        self.ela = np.array(ela)
        self.fps = fps
        self.step = 1/fps
        self.times = np.linspace(0, len(ela)/fps, len(ela))

        # Init classifier: unsupervised
        #self.neighPeak = NearestNeighbors(n_neighbors=2)
        #self.neighTrough = NearestNeighbors(n_neighbors=2)
        self.kmeansPeak = KMeans(n_clusters=2)
        self.kmeansTrough = KMeans(n_clusters=2)

    def get_windows(self, elas=None, blinks=None):
        """ Based on the detection of the blinks (pass the output of BlinkDetector.get_blinks), find the previous and following maximum in the ela signal. For every blink, returns a dict: array of elas between these maxima and the indices of the peak/trough. """
        if blinks == None:
            blinks = self.blinks
        if elas == None:
            elas = self.ela

        local_maxima_indices, _ = sps.find_peaks(elas)

        windows = []
        for start, end in zip(blinks["start_frames"], blinks["end_frames"]):
            # 1. find closest local maximum before the start
            max_start = min(local_maxima_indices[::-1], key=lambda x: x - start > 0)
            max_end   = min(local_maxima_indices, key=lambda x: end - x > 0)
            #print(max_start, start, end, max_end)
            windows.append({
                "max_start": max_start,
                "closing": start - max_start, # relative to window
                "opening": end - max_start,
                "max_end": max_end,
                "window": elas[max_start:max_end+1]
            })

        self.windows = windows
        return windows


    def get_blinks(self, ct=None, ot=None):
        """ Based on the results from self.classify_dif_peaks, find matching pairs of times"""

        ct = ct if ct != None else self.closings_time
        ot = ot if ot != None else self.openings_time
        #print(ct, ot)
        # 1st assumption: a blink starts at a closing trough and ends with a opening peak
        blinks = {"start": [], "end": [], "start_frames": [], "end_frames": []}
        ci = 0 # iterator for ct
        oi = 0 # iterator for ot
        current_trough = ct[0]
        for time in self.times:
            if time in ct and time > current_trough:
                #print(time)
                current_trough = time
                ci = np.where(ct == current_trough)[0][0] + 1 # the NEXT trough
            elif time in ot and time > current_trough:# and not ot[np.where(ot == time)[0][0]+1] < ct[i]:
                if False:#oi+1 < len(ot) and ot[oi+1] < ct[ci]:
                    # if the next opening peak is still before the next closing trough, dont end the blink here
                    pass
                else:
                    blinks["start"].append(current_trough)
                    blinks["end"].append(time) # peaks
                    #blinks["start_frames"].append(self.closings_index[ci])
                    #blinks["end_frames"].append(self.openings_index[oi])
                    if len(ct) == ci:
                        break
                    current_trough = ct[ci]
                oi += 1

        #print(blinks)
        blinks["start_frames"] = (np.array(blinks["start"])*self.fps).astype(int)
        blinks["end_frames"] = (np.array(blinks["end"])*self.fps).astype(int)

        self.blinks = blinks
        return blinks

    def classify_dif_peaks(self, ela=None, times=None):
        """ Based on Baccour et al (2019): uses k-Means on the derivative of the ela signal to find characteristic peaks indicating blinks
        """
        ela = ela if ela != None else self.ela
        times = times if times != None else self.times
        # derivative
        dela = np.diff(ela)/self.step

        # find local maxima -> opening
        peaks_ind, _ = sps.find_peaks(dela) # indices
        peaks = dela[peaks_ind]
        peaks_times = times[peaks_ind]
        #print(peaks)

        # find local minima -> closing
        trough_ind, _ = sps.find_peaks(-dela)
        trough = dela[trough_ind]
        trough_times = times[trough_ind]

        # classify extrema
        samplePeaks = peaks.reshape(len(peaks), 1)
        sampleTrough = trough.reshape(len(trough), 1)
        #self.neighPeak.fit(samplePeaks)
        #self.neighTrough.fit(sampleTrough)
        self.kmeansPeak.fit(samplePeaks)
        self.kmeansTrough.fit(sampleTrough)

            # get the cluster indices with the real peaks/troughs, as those can vary statistically
        peaksCluster = self.kmeansPeak.cluster_centers_.argmax()
        troughCluster = self.kmeansTrough.cluster_centers_.argmin()

        openings = peaks[self.kmeansPeak.labels_ == peaksCluster]
        closings = trough[self.kmeansTrough.labels_ == troughCluster]
        openings_time = peaks_times[self.kmeansPeak.labels_ == peaksCluster]
        closings_time = trough_times[self.kmeansTrough.labels_ == troughCluster]
        #print(self.kmeansPeak.labels_)
        self.openings_index = peaks_ind[self.kmeansPeak.labels_ == peaksCluster]
        self.closings_index = trough_ind[self.kmeansTrough.labels_ == troughCluster]

        plt.plot(times[:-1]*self.fps, dela/15, label="dif")
        #plt.plot(times, ela*15, label="base")
        #plt.scatter(peaks_times, peaks, marker="x", color="r", label="peaks")
        #plt.scatter(trough_times, trough, marker="x", color="g", label="trough")

        plt.scatter(closings_time*self.fps, closings/15, marker="o", color="r", label="trough")
        plt.scatter(openings_time*self.fps, openings/15, marker="o", color="g", label="peak")

        plt.legend()
        #plt.show()

        # would returning the actual values not only the times be relevant?
        self.closings_time = closings_time
        self.openings_time = openings_time
        return closings_time, openings_time



if __name__=="__main__":
    #file = "/home/ma4096/Documents/GitHub/ELAblink/paper/benchmarks/replication/live_blinks_original.json"
    from utils.DMD import Openlabel
    from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

    file = "/home/ma4096/Documents/GitHub/ELAblink/paper/benchmarks/baccourdetector/real_DMD3.json"
    labels = "/media/ma4096/5a373a7a-8360-4083-8bbd-29916c520947/datasets/dmd/compiled/3.json"

    ol = Openlabel(labels)
    eyes_closed = ol.get_action_bool("eyes_state/close")
    blinks = ol.get_action_bool("blinks/blinking")

    with open(file, "r") as f:
        data = json.load(f)

    elas = sps.savgol_filter(data["ELA_corrected"], 15, 4)
    #elas = np.array(data["ELA_corrected"])
    bd = BlinkDetector(elas, data["FPS"])
    ct, ot = bd.classify_dif_peaks(bd.ela, bd.times)

    predblinks = bd.get_blinks(ct, ot)
    bblinks = ol._get_bool_from_start_end(predblinks["start_frames"], predblinks["end_frames"], total_frames=len(blinks))


    plt.plot(data["ELA_corrected"], label="raw")
    #plt.plot(data["ELA_corrected"], label="corrected")
    plt.plot(elas, label="filtered")
    plt.plot(80-eyes_closed*80, "g:", label="closed")
    plt.plot(80-blinks*80, "r:", label="blinks")
    #plt.plot(80-(elas < 30)*80, "r--", label="cutoff blinks")

    plt.plot(80-np.array(bblinks)*80, "r-", label="pred1")

    plt.legend()
    plt.show()
    #print(ct)
    #print(ot)
    gt = np.logical_or(blinks, eyes_closed)
    for i in range(0, 60, 5):
        bina = elas < i
        #print(f"Cutoff {i}:\t{accuracy_score(gt, bina):.3f} accuracy\t{precision_score(bina, gt):.3f} precision\t\t{recall_score(bina, gt):.3f} recall\t{f1_score(bina, gt):.3f} f1")
    print(f"Peaks method: {accuracy_score(gt, bblinks):.3f} accuracy\t{precision_score(bblinks, gt):.3f} precision\t{recall_score(bblinks, gt):.3f} recall\t{f1_score(bblinks, gt):.3f} f1")


    # blink analysis
    from Blink2 import Blink
    windows = bd.get_windows()

    times = []
    x = np.linspace(0, len(elas)/data["FPS"], len(elas))
    plt.plot(x, elas, "r")
    
    #plt.plot(x, data["ELA_corrected_filtered"], "b")
    for window in windows:
        #print(window)
        bl = Blink(window["window"], data["FPS"], window["closing"], window["opening"], window["max_start"])
        rdict = bl.find_times()
        plt.plot(rdict["points"]["x"], rdict["points"]["y"], "g-")
        times.append(rdict)
    plt.show()

    def ref(ar, name):
        return [a[name] for a in ar]

    #plt.hist([ref(times, "closing"), ref(times, "closed"), ref(times, "opening")], labels=["closing", "closed", "opening"])
    #plt.show()