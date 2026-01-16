import numpy as np
import pandas as pd
from scipy import interpolate
import scipy.signal as sps
import matplotlib.pyplot as plt
import json

#from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
import scipy.signal as sps
#import matplotlib.pyplot as plt
try:
    from .utils.DMD import Openlabel
    from .utils.utils import metric_detection_rate
except:
    from utils.DMD import Openlabel
    from utils.utils import metric_detection_rate

class StepBlinkDetector:
    """ Create new BlinkDetector objects and get blinks every STEP elements. Control the amount of data passed into the object (include). Useful for shifting blinking behaviour or (semi) online detection.

    :param int step: every how many steps (added datapoints) the blinks should be analyzed
    :param int include: how many datapoints should be included in each BlinkDetector object.
    :param optional|int fps: fps of the video
    :param optional|list ela: directly pass ela values
    :param optional|string overlap: when casting blink events to a common list, should the older or the younger window (when overlapping) overwrite the other? (older: first, younger: last)
    :param optional|str label_file: pass a file containing labels of blinks in the Openlabel format (if the string ends in -OL) or the output format of labels from the blender pipeline (-BL). If set, also returns the detection accuracy (DA) when calling merge_windows().
    """

    def __init__(self, step, include, fps=30, ela=[], overlap="last", label_file=None):
        #print(f"Initiated StepBlinkDetector, step={step}, include={include} frames")

        self.step = step
        self.include = include
        self.ela = ela
        self.fps = fps

        self.last = 0
        self.all_windows = {}

        self.overlap = overlap

        self.calc_DA = False
        if label_file != None:
            self.calc_DA = True
            ind = label_file[-3:]
            match ind:
                case "-BL":
                    with open(label_file[:-3], "r") as f:
                        dic = json.load(f) # remove the last three characters: format indication -OL or -BL
                        self.gt = Openlabel._get_bool_from_start_end(np.array(dic["start"])*fps, np.array(dic["stop"])*fps)
                case "-OL":
                    ol = Openlabel(label_file[:-3])
                    self.gt = ol.get_blink_bool()



        #if len(ela) > 0:
        #    self.bulk_check_blinks()

    def add_ela(self, ela):
        """ Add a new ela value to the list, call once per loop """
        self.ela.append(ela)

    def bulk_check_blinks(self, axes=[None, None]):
        for i in range(0, len(self.ela), self.step):
            #print("BULK CHECK", i, len(self.ela))
            self.check_blinks(ela=self.ela[:i], axes=axes)

        self.final_blinks(axes=axes)

    def final_blinks(self, axes=[None, None]):
        """ Force check_blinks at the current length of self.ela without checking if the step has been reached. Used at the end of a video """
        return self.check_blinks(force=True, axes=axes)

    def check_blinks(self, ela=None, axes=[None, None], force=False):
        """ Check if the next step has been reached. If True, generate blink list based on step and include, return (windows, True). If false, return (empty list, False)

        :param optional|plt.ax ax: plt axis to plot the blinks onto (call by reference, does not get returned)
        """
        if ela == None:
            ela = self.ela.copy()

        #print(ela)
        if not self.last + self.step <= len(ela) and not force:
            return [], False

        self.last = len(ela)
        
        local_ela = ela[-self.include:] if self.include < len(ela) else ela
        plot_offset = max(self.last - self.include, 0)

        bd = BlinkDetector(local_ela, self.fps)
        windows = bd.full(axes=axes, plot_offset=plot_offset)
        # max_start and max_end are global indices, but relative to the ela list passed to the BlinkDetector.
        #for i, window in windows.iterrows():
            #box = len(ela) - len(local_ela)
            #window["max_start"] += box
            #window["max_end"] += box
            #window["global_closing"] = window["max_start"] + window["closing"]
            #window["global_opening"] = window["max_end"] - window["opening"]
        box = len(ela) - len(local_ela)
        windows["max_start"] += box
        windows["max_end"] += box
        windows["global_closing"] = windows["max_start"] + windows["closing"]
        windows["global_opening"] = windows["max_end"] - windows["opening"]

        #print("CHECK BLINKS box", box)
        #print(windows)
        #print("Window global closing/opening min/max:", windows["global_closing"].min(), windows["global_opening"].max())

        self.all_windows[str(len(ela))] = windows

        #print(windows["global_opening"])
        return windows, True

    def merge_windows(self, overlap):
        # prevent crash when there are no detected blinks:
        if len(list(self.all_windows.values())[0]) == 0:
            return pd.DataFrame()

        #all_blinks = pd.DataFrame(columns=self.all_windows)
        all_blinks = pd.DataFrame(columns=list(self.all_windows.values())[0].columns)

        #print(all_blinks.head())
        #print(f"MERGING WINDOWS...\nEach window: {', '.join([str(len(w)) + '@' + str(k) for k,w in self.all_windows.items()])}")

        for end, window in self.all_windows.items():

            #ndf = pd.DataFrame(window)
            ndf = window.copy()

            if all_blinks.shape[0] == 0 or not window["global_closing"].min() < all_blinks["global_opening"].max():
                # if the list is empty or the last blink in the prev collected blinks is before the first detected blink in the current window: merge without problems
                #all_blinks += window
                all_blinks = pd.concat((all_blinks, ndf), ignore_index=True)
                #print("New or no overlap")
                #print(f"After {end}, all_blinks={all_blinks.shape[0]}")
                continue

            # otherwise, we have possible overlaps (check intersections)
            
            # create new df without the overlapping section
            nall_blinks = all_blinks[all_blinks["global_closing"] < ndf["global_opening"][0]]

            #print("NALL BLINKS", nall_blinks.shape)

            new_lines = []

            # track all appended rows. Stores the indices of either the blinks in the old or new df (depends on passed overlap type)
            # Prevents doubles
            appended_dom = []
            removed_res = []

            all_blinks_iterator = all_blinks[all_blinks["global_closing"] >= ndf["global_opening"].min()]#.iterrows()
            new_blinks_iterator = ndf[ndf["global_opening"] <= all_blinks["global_closing"].max()]

            # check for duplicates
            #print("MERGE DUPLICATES")
            #print("all_blinks_iterator", all_blinks_iterator.drop("window", axis=1).duplicated().any())
            #print("new_blinks_iterator", new_blinks_iterator.drop("window", axis=1).duplicated().any())

            for i, nrow in new_blinks_iterator.iterrows():
                nset = set(range(nrow["global_closing"], nrow["global_opening"] + 1))

                for j, arow in all_blinks_iterator.iterrows():
                    # iterate over all blinks in the overlapping area
                    #print(arow)
                    aset = set(range(int(arow["global_closing"]), int(nrow["global_opening"]+1)))

                    if overlap == "first":
                        dom_row = arow
                        res_row = nrow
                        dom_ind = j
                        res_ind = i
                    elif overlap == "last":
                        dom_row = nrow
                        res_row = arow
                        dom_ind = i
                        res_ind = j

                    overlaps = len(nset.intersection(aset)) != 0

                    if overlaps:
                        if dom_ind not in appended_dom:
                            appended_dom.append(dom_ind)
                            new_lines.append(dom_row.to_dict())
                            if res_ind not in removed_res: removed_res.append(res_ind)

                    #else:
                        #print(f"No overlap at i={i}, j={j}: {nrow.to_numpy()} ;;;;; {arow.to_numpy()}")

            # add windows from old and new that had no overlaps
            dom_it, res_it = tuple([all_blinks_iterator, new_blinks_iterator][::(1 if overlap=="first" else -1)])

            not_appended_dom_selector = [i not in appended_dom for i in range(dom_it.shape[0])]
            not_overlapped_res_selector = [i not in removed_res for i in range(res_it.shape[0])]

            # merge everything
            # pre-overlap, overlap, post-overlap

            nndf = ndf[ndf["global_opening"] > all_blinks["global_closing"].max()]

            all_blinks = pd.concat((
                nall_blinks, 
                pd.DataFrame(new_lines),
                dom_it[not_appended_dom_selector],
                res_it[not_overlapped_res_selector],
                nndf), ignore_index=True).sort_values(by=["max_start"], ignore_index=True)

            # remove duplicates
            all_blinks = all_blinks.drop_duplicates(subset=["max_start", "max_end"]).reset_index(drop=True)

            #print(f"After {end}, all_blinks={all_blinks.shape[0]}")

        # DEBUG
        #print("ALL BLINKS GLOBAL OPENING/CLOSING (min, max):", all_blinks["global_closing"].min(), all_blinks["global_opening"].max())
        #print(all_blinks)

        # if the blink detection accuracy should be calculated:
        if self.calc_DA:
            det = Openlabel._get_bool_from_start_end(all_blinks["max_start"].to_numpy(), all_blinks["max_end"].to_numpy())

            print("LEN OF DET AND GT", len(det), len(self.gt))
            DA, rd = metric_detection_rate(det, self.gt)
            return all_blinks, {"DA": DA} | rd

        return all_blinks


class BlinkDetector:
    """ This class implements methods to find blinks in ELA data offline. Pass a 1D-array of ELA values paired with an FPS value.

    This only DETECTS blinks, analysis is done with classes provided in Blink2.py based on the cut signals from this step. 

    Filter the signal beforehand.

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

    def full(self, blinks=False, axes=[None, None], plot_offset=0):

        self.classify_dif_peaks(axes=axes, plot_offset=plot_offset)

        b = self.get_blinks(ax=axes[0])
        if blinks:
            return b

        return pd.DataFrame(self.get_windows(ax=axes[0]))


    def pad_windows(self, windows=None, common_arms=None):
        """ takes all windows and unifies the length of their arrays by appending np.nan at the front and the end. All windows get centered on their minimum (maximum closedness). Useful for preparing data for further machine learning applications.
        
        CURRENTLY UNUSED.
        """
        windows = self.windows.copy() if windows == None else windows.copy()

        if common_arms != None:
            front = max([x["center"] for x in windows])
            post = max([len(x["window"]) - x["center"] for x in windows])
        else: 
            front = common_arms[0]
            post = common_arms[1]

        for window in windows:
            this_post = len(window["window"]) - center - 1
            missing_front = front - center
            missing_back = post - this_post

            window["window"] = [np.nan]*missing_front + window["window"] + [np.nan]*missing_back

        self.padded_windows = windows
        return window

    def get_windows(self, elas=None, blinks=None, ax=None, common_arms=None):
        """ Based on the detection of the blinks (pass the output of BlinkDetector.get_blinks), find the previous and following maximum in the ela signal. For every blink, returns a dict: array of elas between these maxima and the indices of the peak/trough. 
        
        Unless self.step is involved, everything is in frames instead of seconds

        :param optional|iterable common_arms: iterable of two int. The first int ist the number of entries before the minimum in the ela signals, the second the number of entries after the minimum. Extra entries are initialized as np.nan.
        """
        if blinks == None:
            blinks = self.blinks
        if elas == None:
            elas = self.ela

        #mean = np.mean(elas)

        local_maxima_indices, _ = sps.find_peaks(elas)

        windows = []
        i = 0
        for start, end in zip(blinks["start_frames"], blinks["end_frames"]):
            i += 1
            # 1. find closest local maximum before the start
            max_start = min(([0] + list(local_maxima_indices))[::-1], key=lambda x: x - start > 0)
            max_end   = min(([0] + list(local_maxima_indices)), key=lambda x: end - x > 0)

            if start - max_start < 0:
                pass
                #max_start = local_maxima_indices[-1]

            if max_end < max_start: # if the end of the elas is reached
                max_end = len(elas)-1

            window = elas[max_start:max_end+1]
            #print(start, end, window, elas[start:end], max_start, max_end)
            center = np.argmin(window)

            # hard stop: if the frontal amplitude is under 10°, skip this
            """if window[0] - window[center] < 10:
                print("Blink between " + str(start) + " and " + str(end) + " skipped, as it didnt go below the threshhold: amplitude=" + str(window[0] - window[center]))
                continue"""

            # also, if a maximum between the falling/rising edges is higher as the start or end points of the window, skip
            max_window = max(window[1:-1])
            if max_window > max(window[0], window[-1]):
                print("Blink between " + str(start) + " and " + str(end) + " skipped, as it has a maximum between the falling/rising (" + str(max_window) + ") edges that is higher than both the start and end of the window")
                continue

            # calculate the PERCLOS as the ratio of frames with ELA < 20 deg to the total frames between the end of this and the end of the last window
            PERCLOS_CUTOFF = 20 # tried 30: decreases VA

            last_end = 0 if len(windows) == 0 else windows[-1]["max_end"]
            relevant_elas = np.array(elas[last_end:max_end])
            perclos = len(relevant_elas[relevant_elas < PERCLOS_CUTOFF]) / len(relevant_elas)


            #print("MAXSTART, START, END", max_start, start, end, i)
            window = {
                "max_start": max_start,
                "closing": start - max_start, # relative to window
                "opening": end - max_start,
                "max_end": max_end,
                "window": window,
                "center": center,
                "perclos": perclos
            }
            windows.append(window)
            #assert start - max_start > 0, str(window)
                #print(i)
                #print(local_maxima_indices)
                #raise ValueError("Assertion:")

        self.windows = windows
        return windows


    def get_blinks(self, ct=None, ot=None, ax=None):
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
                ci += 1# np.where(ct == current_trough)[0][0] + 1 # the NEXT trough
            elif time in ot and time > current_trough:# and not ot[np.where(ot == time)[0][0]+1] < ct[i]:
                if False:#oi+1 < len(ot) and ot[oi+1] < ct[ci]:
                    # if the next opening peak is still before the next closing trough, dont end the blink here
                    pass
                else:
                    blinks["start"].append(current_trough)
                    blinks["end"].append(time) # peaks
                    #blinks["start_frames"].append(self.closings_index[ci])
                    #blinks["end_frames"].append(self.openings_index[oi])
                    ci += 1
                    if len(ct) == ci:
                        break
                    current_trough = ct[ci]
                oi += 1

        #print(blinks)
        blinks["start_frames"] = (np.array(blinks["start"])*self.fps).astype(int)
        blinks["end_frames"] = (np.array(blinks["end"])*self.fps).astype(int)

        self.blinks = blinks
        return blinks

    def classify_dif_peaks(self, ela=None, times=None, axes=[None, None], plot_offset=0):
        """ Based on Baccour et al (2019): uses k-Means on the derivative of the ela signal to find characteristic peaks indicating blinks
        """
        ela = ela if ela != None else self.ela
        times = times if times != None else self.times


        # derivative
        #dela = np.diff(ela)/self.step
        # central difference with the first and last entry being left/right difference
        dela = np.array([2*(ela[1] - ela[0])] + [l-f for f,l in zip(ela[:-2], ela[2:])] + [2*(ela[-1] - ela[-2])]) / (2*self.step)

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

        openings_ela = ela[peaks_ind][self.kmeansPeak.labels_ == peaksCluster]
        closings_ela = ela[trough_ind][self.kmeansTrough.labels_ == troughCluster]

        openings_time = peaks_times[self.kmeansPeak.labels_ == peaksCluster]
        closings_time = trough_times[self.kmeansTrough.labels_ == troughCluster]
        #print(self.kmeansPeak.labels_)
        self.openings_index = peaks_ind[self.kmeansPeak.labels_ == peaksCluster]
        self.closings_index = trough_ind[self.kmeansTrough.labels_ == troughCluster]

        if axes[0] != None:
            plot_offset_time = plot_offset / self.fps

            ax = axes[0]
            ax2 = axes[1]
            ax2.plot(times[:len(dela)] + plot_offset_time, dela, "b:", label="dELA/dt")
            ax.plot(times + plot_offset_time, ela, "b-", label="ELA")
            ax2.scatter(closings_time + plot_offset_time, closings, marker="o", color="r", label="trough")
            ax2.scatter(openings_time + plot_offset_time, openings, marker="o", color="g", label="peak")
            ax.scatter(closings_time + plot_offset_time, closings_ela, marker="o", color="r", label="trough")
            ax.scatter(openings_time + plot_offset_time, openings_ela, marker="o", color="g", label="peak")

            ax2.set_ylabel("dELA/dt in °/s")
            ax.set_ylabel("filtered ELA in °")
            ax2.set_xlabel("Video time in s")
            #ax2.tick_params(axis="y", labelcolor="b")
            #ax2.set_ylim([-300, 1000])

        #plt.legend()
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
