""" Alternative implementation of a blink analysis """
import numpy as np
import matplotlib.pyplot as plt

class Blink:
    """ Pass a list of elas values with a single center mininum (like detected with BlinkKNN)"""

    def __init__(self, ela, fps, closing_index=0, opening_index=1, global_start=0, prev_blink_frame=0, perclos=0):
        self.elas = np.array(ela)
        self.step = 1/fps
        self.global_start = global_start

        self.perclos = perclos

        self.prev_blink_frame = prev_blink_frame

        self.ci = closing_index
        self.oi = opening_index
        # redo the filtering
        #self.diff = np.diff(ela)#/self.step
        # central difference for it to have the same number of entries as the ela list.
        self.diff = np.array([2*(ela[1] - ela[0])] + [l-f for f,l in zip(ela[:-2], ela[2:])] + [2*(ela[-1] - ela[-2])]) / 2# / (2*self.step)

        #plt.plot(self.diff)
        #plt.plot(self.elas)

        #rdict = self.find_times()
        #points = rdict["points"]
        #plt.plot(points["x_local"], points["y"])

        #plt.show()

    def find_times(self, ax=None):
        """ Old name, more fitting would be get_features """


        # E <-> ELA
        # 1. find maxima and minimum for the horizontal lines
        #print(self.elas, self.elas.shape, self.ci, self.global_start*self.step, self.global_start)
        #print("BLINK ELA AND CI", self.elas, self.ci, self.global_start)
        E_start_ind = self.elas[:self.ci]
        E_max_start = self.elas[E_start_ind.argmax() if len(E_start_ind) > 0 else 0] # common source of exceptions...
        E_max_end   = self.elas[self.oi + self.elas[self.oi:].argmax()]
        E_min       = self.elas[self.ci + self.elas[self.ci:self.oi].argmin()]
        #print(E_max_start, E_max_end, E_min)

        # 2. find the anchor points of the tangent on falling and rising edge
        E_closing = self.elas[self.ci]
        E_opening = self.elas[self.oi]

        # 3. find the derivatives
        m_closing = self.diff[self.ci]
        m_opening = self.diff[self.oi]
        #print(m_closing, m_opening, E_closing, E_opening)

        # 4. calculate the timings (in float frames) of the intersections
        f1 = (E_max_start - E_closing)/m_closing + self.ci
        f2 = (E_min - E_closing)/m_closing + self.ci
        f3 = (E_min - E_opening)/m_opening + self.oi
        f4 = (E_max_end - E_opening)/m_opening + self.oi
        #print(f1, f2, f3, f4)

        # 5. calculate the closing, closed and opening times
        closing = (f2 - f1) * self.step
        closed  = (f3 - f2) * self.step
        opening = (f4 - f3) * self.step

        # 6. calculate the end differences (difference in maxima)
        dif = E_max_start - E_max_end

        # 7. calculate the amplitude/velocity ratio of closing phase(inspired Dreißig et al (2020))
        av_ratio = (E_max_start - E_min)/m_closing

        # 8. calculate the relative amplitude
        E_max_max = max(E_max_start, E_max_end)
        amplitude = (E_max_max - E_min)/E_max_max

        # 9. calculate the average integral of the reopening phase
        end_frame = min(int(2*f4 - f3), len(self.elas))
        indices = np.arange(int(f3 + 1), end_frame) # maybe add +1 to both?
        area = np.sum(E_max_end - self.elas[indices])
        container = (E_max_end - E_min) * len(indices)
        avint = area / container

        # 10. calculate the peropening as the ratio of opening/duration
        duration = closing + closed + opening
        peropening = opening/duration

        # 10. combine into dictionary, so that additional metrics can be easily added without changing every function call
        rdict = {
            "closing": closing,
            "closed": closed,
            "opening": opening,
            "duration": duration,
            "difference": dif,
            "center": ((f2+f3)/2 + self.global_start)*self.step,
            "av_ratio": av_ratio,
            "prev_time": (self.global_start - self.prev_blink_frame)*self.step,
            "amplitude": amplitude,
            "avint": avint,
            "peropening": peropening,
            "perclos": self.perclos,
            "start_time": self.global_start*self.step # not a real feature, just for tracking when windowing for DrowsinessDetector
        }
        points = {
            "x_local": [f1, f2, f3, f4],
            "x": np.array([f1, f2, f3, f4])*self.step + (self.global_start+0.25)*self.step,# + self.step/2,
            "y": [E_max_start, E_min, E_min, E_max_end]
        }
        rdict["points"] = points

        if ax != None:
            ax.plot(points["x"], points["y"], "g-")
            ax.annotate(f"{closing:.3f}s : {closed:.3f}s : {opening:.3f}s", (points["x"][1], E_min))

        return rdict