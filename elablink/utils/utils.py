""" General utilities for data handling """
import numpy as np


def to_time_series(ar, seq_length):
    """ Takes a n 1D list/array and returns a seq_length x n array 
    
    Example: ar = [1,2,3], seq_length=3 ->
    [[0,0,1],
     [0,1,2],
     [1,2,3]]
    """
    out = np.zeros((len(ar),seq_length))
    ar = np.array(ar)
    nar = len(ar)
    for i in range(seq_length):
        out[:,seq_length-i-1] += np.hstack((np.zeros(i), ar[:nar-i]))
    return out

def metrics_fpr(prediction, groundtruth):
    """ Calculate f1-score, precision and recall for two boolean arrays of the same length. Either boolean arrays or castable to boolean arrays.
    
    Copied here from utils_external (see https://github.com/ma4096/utils)

    :returns: tuple<float> f1, precision, recall
    """
    p = np.array(prediction).astype(bool)
    g = np.array(groundtruth).astype(bool)

    tp = np.logical_and(p,g) # true positives
    n_tp = len(tp[tp])

    if n_tp == 0:
        warnings.warn("No true positives found. This could indicate a bug before passing the lists to metrics_fpr.")
        return 0,0,0


    n_pos_pred = len(p[p]) # number of all positiv predictions
    precision = n_tp/n_pos_pred
    
    n_pos_g = len(g[g]) # number of all positives
    recall = n_tp/n_pos_g

    f1 = 2*(precision*recall)/(precision+recall)
    return f1, precision, recall

def metric_detection_rate(prediction, groundtruth, display=False):
    """Named Detection Accuracy (DA) in the paper.
    
    Finds each window with the arrays being true and performs intersection analysis. This metric is defined in the paper. 
  
    CURRENTLY BROKEN/FALSE IMPLEMENTED
    """

    pred_windows = []
    ground_windows = []
    
    cur_val_pred, cur_val_ground = False, False
    cur_pred, cur_ground = set([]), set([]) # sets
    for i, val in enumerate(prediction):
        if val:
            cur_pred.add(i)
            cur_val_pred = True
        elif cur_val_pred and not val:
            pred_windows.append({"frames": cur_pred, "unions": 0})
            cur_pred = set([])
            cur_val_pred = False
    if cur_val_pred: pred_windows.append({"frames": cur_pred, "unions": 0})

    for i, val in enumerate(groundtruth):
        if val:
            cur_ground.add(i)
            cur_val_ground = True
        elif cur_val_ground and not val:
            ground_windows.append({"frames": cur_ground, "unions": 0})
            cur_ground = set([])
            cur_val_ground = False
    if cur_val_ground: ground_windows.append({"frames": cur_ground, "unions": 0})

    TP = 0
    print("Found " + str(len(pred_windows)) + " detected events and " + str(len(ground_windows)) + " labeled events.")
    for fd in pred_windows:
        for fg in ground_windows:
            #print(fd, fg)
            if len(set.intersection(fd["frames"], fg["frames"])) != 0:
                #print(fd, fg)
                fd["unions"] += 1
                fg["unions"] += 1
                TP += 1

    ER = len([1 for x in pred_windows if x["unions"]==0] + [1 for x in ground_windows if x["unions"]==0])

    DR = TP/(TP + ER)
    if display:
        print("Detection rate: " + str(DR) + ", with " + str(TP) + " true positives and " + str(ER) + " false positives or false negatives")
    return DR, {
        "n_labeled_events": len(ground_windows)
    }

def metric_iou(list1, list2):
    # this function is copied from AI (ChatGPT-4o mini)
    intersection = sum(a and b for a, b in zip(list1, list2))
    union = sum(a or b for a, b in zip(list1, list2))
    return intersection / union if union != 0 else 0

def sigmoid(a):
    return 1/(1+np.exp(-a))

def avg_sigmoid(e1, e2, angle, w=4):
    return e1*sigmoid(-w*angle) + e2*sigmoid(w*angle)
