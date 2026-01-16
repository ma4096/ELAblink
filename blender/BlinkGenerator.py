import numpy as np
from scipy.stats import johnsonsu, skewnorm
from scipy import interpolate
import matplotlib.pyplot as plt

class BlinkGenerator:
    """ Implements methods to generate a blink from different metrics. Base values for alert and drowsy (BlinkGenerator.s) are from Caffier, Erdmann and Ullsperger (2003): 'Experimental evaluation of eye-blink parameters as a drowsiness measure - ProQuest' """

    s = {
        "alert": {
            "blinkduration": { # ms
                "mean": 202.24,
                "sd": 38.4,
                "skewness": 0.989,
                "kurtosis": 3.09
            },
            "closingtime": { # ms
                "mean": 63,
                "sd": 1.8
            },
            "reopeningtime": { # ms
                "mean": 138.36,
                "sd": 5.53
            },
            "blinkfrequency": { # 1/min
                "mean": 16.33,
                "sd": 1.64
            },
            "longclosureduration": { # "proportion of long closure duration blinks"
                "mean": 9.19,
                "sd": 2.53
            }
        },
        "drowsy": {
            "blinkduration": { # ms
                "mean": 258.57,
                "sd": 47.42,
                "skewness": 0.28,
                "kurtosis": 1.13
            },
            "closingtime": { # ms
                "mean": 71,
                "sd": 2.01
            },
            "reopeningtime": { # ms
                "mean": 186.61,
                "sd": 6.53
            },
            "blinkfrequency": { # 1/min
                "mean": 15.84,
                "sd": 1.79
            },
            "longclosureduration": { # "proportion of long closure duration blinks"
                "mean": 28.78,
                "sd": 2.53
            }
        }

    }

    def __init__(self):
        self.rng = np.random.default_rng()

    def get_blink_sequence(self, duration, state="alert", noise=True, configdict={}):
        """Based on some meta information, this generates a random ELA signal sampled from the attributes in Caffier at al. according to the binary drowsiness state

        Args:
            duration (int): Duration of the signal in seconds
            state (str, optional): "alert" or "drowsy". Defaults to "alert".
            noise (bool, optional): Decide if random noise should be added. Defaults to True.
            configdict (dict, optional): Additional configuration information. Defaults to {}.

        Returns:
            list, list, dict: a list of timestamps matching the second list of ELA values at these times, and dictionary with additional returns (mostly stats), including position/orientation of the camera and the noise added.
        """
        self.config_dict = configdict

        if "noise" in configdict:
            noise = configdict["noise"]

        config = self.s[state]
        steps = 60/self.get_random(config["blinkfrequency"], size=int(duration*config["blinkfrequency"]["mean"]/60*1.5))
        
        blink_tracker = 0

        assert duration > 1
        current_time = 0.5 # 0 of last blink
        peak = 0
        times, ELAs = np.array([0]), np.array([90])
        labels = {"start": [], "stop": []}

        while current_time < duration and "replication_ela" not in configdict:
            if noise:
                peak = np.random.rand()*20

            local_times, ELA = self.get_single_blink(state=state, peak=peak)
            new_times = local_times/1000 + current_time

            last_time, first_time = times[-1], new_times[0]
            last_ELA, first_ELA = ELAs[-1], ELA[0]
            filler_times = np.linspace(last_time, first_time, 100, endpoint=False)[1:]
            filler_ELAs = np.linspace(last_ELA, first_ELA, 100, endpoint=False)[1:]

            labels["start"].append(new_times[0])
            labels["stop"].append(new_times[-1])

            times = np.hstack((times, filler_times, new_times))
            ELAs = np.hstack((ELAs, filler_ELAs, ELA))

            #step = 60/self.get_random(config["blinkfrequency"])
            step = steps[blink_tracker]
            blink_tracker += 1
            current_time += step

        # fill the gap to the end of the duration one final time
        last_time, first_time = times[-1], duration
        last_ELA, first_ELA = ELAs[-1], ELAs[-1]
        filler_times = np.linspace(last_time, first_time, 100, endpoint=False)[1:]
        filler_ELAs = np.linspace(last_ELA, first_ELA, 100, endpoint=False)[1:]

        times = np.hstack((times, filler_times))
        ELAs = np.hstack((ELAs, filler_ELAs))

        if noise:
            ELAs = ELAs + np.random.normal(0, 5, size=len(ELAs))
            ELAs = ELAs + np.sum(np.array([[(np.random.rand()*8-4)*np.sin(n*times)] for n in [0.1, 0.3, 0.5, 0.7]]), axis=0).flatten()

            # offset of the blink center
            offset = np.sum(np.array([[(np.random.rand()*16-8)*np.sin(n*times)] for n in [0.1, 0.3, 0.5, 0.7]]), axis=0).flatten()

            # move camera on a random path, keep oriented to center
            # TODO: pull out of noise?
            d = -0.4
            camera_times = self.check_config(np.arange(0, duration, 8), "camera_times") # every 8 seconds to a new position
            l = len(camera_times)

            rand = np.random.normal(0, scale=0.1, size=l)
            camera_dx = self.check_config(rand, "camera_dx")
            rand = np.random.normal(0, scale=0.1, size=l) # np.random.rand(len(camera_times)) - 0.5
            camera_dz = self.check_config(rand, "camera_dz") # center on 0
            
            p_temp = np.array([camera_dx, [-d]*l, camera_dz])
            p = p_temp / np.linalg.norm(p_temp, axis=0)
            #print(p, "\n", p_temp)
            camera_angle_x = np.arccos(-p[2,:]) # all y coordinates

            n_temp = np.array([[0]*l, np.sin(camera_angle_x), -np.cos(camera_angle_x)])
            
            camera_angle_z = np.arccos(np.sum(p*n_temp, axis=0)) * ((camera_dx > 0).astype(int)*2 - 1)

            camera = {
                "dx": camera_dx,
                "dz": camera_dz,
                "times": camera_times,
                "angle_x": (np.pi - camera_angle_x),
                "angle_z": camera_angle_z
            }

        else:
            offset = None,
            camera = None

        if "replication_ela" in configdict:
            #print(ELAs)
            ELAs = np.array(configdict["replication_ela"])
            rfps = configdict["replication_fps"]
            times = np.linspace(0, len(ELAs)/rfps, len(ELAs))
            offset = None
            #print(ELAs, times)

        ELAs[ELAs < 0] = 0

        labels["ELA"] = ELAs.tolist()
        labels["times"] = times.tolist()

        rdict = {
            "labels": labels,
            "offset": offset,
            "camera": camera
        }
        return times, ELAs, rdict # times in seconds, ELAs in degrees

    def get_single_blink(self, state="alert", peak=0):
        """Generate a single blink from data from Caffier et al.

        Args:
            state (str, optional): "alert" or "drowsy". Defaults to "alert".
            peak (float, optional): Minimum ELA value that should be reached in the blink. Defaults to 0.

        Returns:
            list, list: times and matched ELA values
        """
        config = self.s[state]

        # 0: heuristic ELA approximations
        base = 60
        amp = peak - base

        # 1. get parameters
        duration = self.get_random(config["blinkduration"])
        reopeningtime = self.get_random(config["reopeningtime"])
        closingtime = self.get_random(config["closingtime"]) # not used

        # Check for conditions from Caffier et al
        if not (50 <= duration <= 500 and closingtime < 150):
            # recursive call until an acceptable blink is reached.
            print("Recursive get_single_blink call due to duration (" + duration + ") or closingtime (" + closingtime)
            return self.get_single_blink(state=state)

        # 1.5 closed time is not provided in Caffier et al :(
        closedtime = 0.2*duration # heuristic

        # 2. calculate timestamps
        endtime = reopeningtime
        starttime = -closingtime#endtime - duration # should be < 0
        duration = closingtime + reopeningtime

        # 3: get coefficients of "regressed" linear functions
        #    rising: ELA = m1*t + b, falling: ELA = m2*t + b
        b = (0.9*amp*duration)/(duration - closedtime)
        m1 = -b/starttime
        m2 = -b/endtime

        # 4: get applicable times for linear approximations, 0.15 is heuristic
        startrising, stoprising = (0.1*amp - b)/m1, (0.9*amp - b)/m1
        startfalling, stopfalling = (0.9*amp - b)/m2, (0.15*amp - b)/m2

        # 5: interpolate
        start, end = startrising*1.2, stopfalling*1.2
        x = [start, startrising, stoprising, 0, startfalling, stopfalling, end]
        y = [0, 0.1*amp, 0.9*amp, amp, 0.9*amp, 0.15*amp, 0]
        
        #print(x, y, starttime)
        tck = interpolate.splrep(x, y, per=1)
        newx = np.hstack([np.linspace(start, stop, 8) for start, stop in zip([start, stoprising, stopfalling], [startrising, startfalling, end])])

        newy = interpolate.splev(newx, tck)
        return newx, newy + base

    def get_random(self, s_part, size=None):
        """ Get a random value from the normal distribution. Pass a part from BlinkGenerator.s (like self.s['alert']['longclosureduration']) or any dict with keys 'mean' and 'sd' to get a value from the defined normal distribution """

        if "kurtosis" in s_part.keys():
            # Johnson parameters
            #a = s_part["skewness"] / 2
            #b = np.sqrt(abs(s_part["kurtosis"] - 3))

            #print(a, b, s_part["mean"], s_part["sd"])
            #return johnsonsu.rvs(a, b, loc=s_part["mean"], scale=s_part["sd"], size=size)
            return skewnorm.rvs(s_part["skewness"], loc=s_part["mean"], scale=s_part["sd"], size=size)

        return self.rng.normal(s_part["mean"], s_part["sd"], size=size)

    def check_config(self, val, name):
        """ internal, for checking if a value is in the config, otherwise just take the passed value. """
        return val if name not in self.config_dict else self.config_dict[name]

if __name__=="__main__":
    bg = BlinkGenerator()
 
    print(bg.get_random(bg.s["alert"]["blinkfrequency"], size=20))

    #for i in range(100):
    #    xa, ya = bg.get_single_blink(state="alert")
    #    plt.plot(xa, ya, color="r")

    #    xd, yd = bg.get_single_blink(state="drowsy")
    #    plt.plot(xd, yd, color="b")
    x, y = bg.get_blink_sequence(30)
    #plt.plot(x, y)
    x, y = bg.get_blink_sequence(30, state="drowsy")
    #plt.plot(x, y)
    #plt.show()
    #print(list(x))
    #print(list(y))