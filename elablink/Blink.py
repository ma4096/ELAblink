import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
from utils_external.math import upsample

class Blink:
    """ Provides a blink object, which takes an array of ELA values of a single blink event and can perform analysis on top of it like described in Caffer et al (2003) "Experimental evaluation of eye-blink parameters as a drowsiness measure"

    :param np.ndarray elas: array of ELA values (1D)
    :param optional|int window: how many value before and after the detected blink are passen
    """
    def __init__(self, elas, fps, window=10):
        #elas = np.array(upsample(elas, 5))
        #assert len(elas) > 2*window, f"The elas array only has {len(elas)} values, but needs at least {2*window} to work."
        lel = list(elas)
        self.baseline = np.mean(lel[:window]+lel[-window:])

        times = np.linspace(0, len(elas)/fps, len(elas)) # initial, original times
        tck = interpolate.splrep(times, elas)
        
        self.fps = fps*5
        #step = 1/self.fps
        self.times = np.linspace(0, len(elas)/fps, len(elas)*5)

        #elas = upsample(elas, 4)
        #print(len(elas), len(self.times))
        elas = interpolate.splev(self.times, tck)
        #print(elas.shape, self.times.shape)

        #self.times = np.arange(0, len(elas)*step, step)


        #elas = np.array(elas)
        peak = np.min(elas)
        self.peak_index = list(elas).index(peak)
        self.amplitude = self.baseline - peak

        self.elas = -(elas - self.baseline)

        self.reject = False
        if self.amplitude/self.baseline < 0.3: # elas is an array with high base and low peak. 0.5 is a heuristically chosen cutoff, with blinks having a weaker amplitude not being counted
            self.reject = True

    def find_times(self):
        #plt.plot(self.times,self.elas) # TODO: Error sometimes with mismatching dimenstion (times 31, elas 32). Could be old floating point error when calculating self.times?

        m1, b1 = self.regress_flank(self.elas[:self.peak_index], self.times[:self.peak_index])
        m2, b2 = self.regress_flank(self.elas[self.peak_index:], self.times[self.peak_index:])

        #print(m1, b1, m2, b2)
        #plt.show()

        t1 = -b1/m1
        t2 = (b2-b1)/(m1-m2)
        t3 = -b2/m2

        t_closing = t2 - t1
        t_opening = t3 - t2

        closed_times = self.times[self.elas > 0.9*self.amplitude]
        t_closed = closed_times[-1] - closed_times[0]

        return t_closing, t_closed, t_opening

    def regress_flank(self, ar, times):
        """ Gets an array and calcs the regression line """
        #ar = np.array(upsample(ar, 5))
        #times = np.array(upsample(times, 5))
        if len(ar) == 0:
            # Error somewhere, whatever :)
            self.rejecte = True
            return 1, 1

        flank1 = ar[ar < 0.9*self.amplitude]
        # prevent from taking values far from peak into account
        low_filter = flank1 > 0.1*self.amplitude
        direction = 1 if ar[0] > ar[-1] else -1
        low_filter_save = []
        for i,x in enumerate(low_filter[::direction]):
            if i > 0:
                low_filter_save.append((x and low_filter_save[i-1]))
            else:
                low_filter_save.append(x)
        low_filter_save = low_filter_save[::direction]


        flank = flank1[low_filter_save]
        flank_time1 = times[ar < 0.9*self.amplitude]
        flank_time = flank_time1[low_filter_save]

        #print(ar, flank1, flank, times, flank_time1, flank_time)
        #print(flank1, flank, low_filter, low_filter_save, direction)
        try:
            m, b = np.polyfit(flank_time, flank, 1)
        except Exception:
            print("EXCEPTION RAISED IN regress_flank") # often happens with microsleep events, when the SVM detected blink is over, but 
            print(flank_time, flank)
            print(flank_time1, low_filter_save, direction)
            #plt.plot(flank_time1, flank1)
            #plt.show()
            return 0.1, 0.1
            #raise Exception
        plt.plot(flank_time,flank, color="r")
        x = np.arange(flank_time[0], flank_time[-1], 0.001)
        plt.plot(x, m*x+b)
        return m,b

    def get_centered_times(self):
        """ Returns an array of times with zero being at the found peak """
        time0 = self.times[self.peak_index]
        return self.times - time0


if __name__=="__main__":
    b = [86.5172049229491, 83.6690114856917, 86.13163598757714, 86.10240995181537, 84.6956980119954, 87.00421500224236, 83.53518488754389, 83.0806676290996, 85.85664307015087, 82.8426873588841, 82.39436156117556, 80.33158044780082, 81.90804039433536, 81.92815777058456, 85.33918494102578, 79.72635861710509, 30.57496992715531, 27.493220088287533, 65.064035069942, 76.76327128790403, 77.96399114083108, 81.39194596147617, 84.54004205339425, 85.3160253815248, 87.45378154195875, 88.36591301876958, 87.19483096367556, 88.52351489616225, 89.13458655356614, 88.72921702633275]
    fps = 30
    #plt.plot(b)
    #plt.show()
    blink = Blink(b, fps)
    print(blink.find_times())