""" This provides methods to load/parse labels of the DMD dataset """

import json
import pandas as pd
import numpy as np
import math

class Openlabel:
    """ Simple interface to read action labels from annotations for video frames """

    def __init__(self, path):
        with open(path, "r") as file:
            self.json = json.load(file)

        self.frames = self.json["openlabel"]["frames"]
        self.actions = self.json["openlabel"]["actions"]


    def get_blink_start_end(self):
        df = self.get_action_intervals("blinking")
        return df["frame_start"], df["frame_end"]

    def get_blink_bool(self):
        """ Get a boolean list for the blink state of every frame"""
        start, end = self.get_blink_start_end()
        start, end = start.to_numpy(), end.to_numpy()
        out = []
        cur_state = 0 # index of label entries

        total_frames = self.json["openlabel"]["frame_intervals"][0]["frame_end"]+1 # goes from 0 to the last mentioned value
        print("total frames:", total_frames)

        for i in range(int(total_frames)):
            
            if cur_state < len(end):
                #print(cur_state)
                if i >= end[cur_state]:
                    cur_state += 1
                    out.append(False)
                elif i > start[cur_state]:
                    out.append(True)
                else:
                    out.append(False)
            else:
                out.append(False)
        return np.array(out)

    def get_action_bool(self, typ):
        start_end = self.get_action_intervals(typ)
        start, end = start_end["frame_start"], start_end["frame_end"]
        start, end = start.to_numpy(), end.to_numpy()
        out = []
        cur_state = 0 # index of label entries

        total_frames = self.json["openlabel"]["frame_intervals"][0]["frame_end"]+1 # goes from 0 to the last mentioned value
        print("total frames:", total_frames)

        for i in range(int(total_frames)):
            
            if cur_state < len(end):
                #print(cur_state)
                if i >= end[cur_state]:
                    cur_state += 1
                    out.append(False)
                elif i > start[cur_state]:
                    out.append(True)
                else:
                    out.append(False)
            else:
                out.append(False)
        return np.array(out)

    @classmethod
    def _get_bool_from_start_end(self, start, end, total_frames=None):
        if total_frames == None:
            total_frames = end[-1]

        out = []
        cur_state = 0 # index of label entries
        for i in range(int(total_frames)):
            
            if cur_state < len(end):
                #print(cur_state)
                if i >= end[cur_state]:
                    cur_state += 1
                    out.append(False)
                elif i > start[cur_state]:
                    out.append(True)
                else:
                    out.append(False)
            else:
                out.append(False)
        return np.array(out)

    def get_action_intervals(self, typ):
        i = 0
        json_action = []
        while True:
            json_action = self.actions[str(i)]
            if typ in json_action["type"]:
                break
            i += 1
        #print("Getting action with index", i, json_action["type"])

        df = pd.json_normalize(json_action["frame_intervals"])
        #print(df.loc[0])
        return df

    def get_last_frame(self):
        return self.json["openlabel"]["frame_intervals"][0]["frame_end"]
