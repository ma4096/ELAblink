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