import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from scipy.special import softmax

from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.metrics import confusion_matrix, classification_report

from .utils.GhoddoosianModel import GhoddoosianModel
from .BlinkKNN import StepBlinkDetector
from .Blink2 import Blink


class DrowsinessDetector:
    """ Class for predicting the drowsiness based on previously calculated metrics of each blink (see Blink2.py). Uses a k-Nearest-Neighbor model. """

    def __init__(self, load_path="", debug=False):
        self.debug = debug
        
        if load_path != "":
            with open(load_path, "rb") as f:
                js = pickle.load(f)
                self.scaler = js["scaler"]
                self.pca = js["pca"]
                self.clf = js["knn"]
                
                self.dprint(f"DD INIT: models loaded from {load_path}")

        # init lists that capture sequentially passed training data
        self.X_coll = []
        self.y_coll = []

        self.last_collected_subject = {}

    def save(self, path):
        self.dprint(f"DD SAVE: saving models to {path}")
        with open(path, "wb") as f:
            pickle.dump({
                "scaler": self.scaler,
                "pca": self.pca,
                "knn": self.clf
            }, f)

    def dprint(self, s):
        """ print text if self.debug """
        if self.debug: print(s)

    def eval(self, X_test, y_test):
        """ Evaluate a wide array of metrics """
        y_pred = np.array(self.predict(X_test)).flatten()
        y_gt = pd.DataFrame(y_test).to_numpy().flatten()
        self.dprint(f"DD EVAL")

        bac = balanced_accuracy_score(y_gt, y_pred)
        ac = accuracy_score(y_gt, y_pred)
        cm = confusion_matrix(y_gt, y_pred)

        self.dprint(classification_report(y_gt, y_pred))
        return {"bac": bac, "ac": ac, "cm": cm}

    def collect_from_inference_results(self, indict, label, t=60, test=False, blink_label_file=None):
        """ Based on (saved) results of an inference. Pass the dict containing fps/FPS, ELA_corrected_filtered. Blinks are detected with include=90s, step=60s (as frames) of the StepBlinkDetector in BlinkKNN. """
        fps = indict["FPS"] if "FPS" in indict else indict["fps"]
        ela = indict["ELA_corrected_filtered"]


        sbd = StepBlinkDetector(int(60*fps), int(90*fps), fps=fps, ela=ela, label_file=blink_label_file)
        sbd.bulk_check_blinks()

        if blink_label_file != None:
            windows, rdDA = sbd.merge_windows(overlap="last")
        else:
            windows = sbd.merge_windows(overlap="last")

        blinks = []
        last_window = {"max_start": 0}
        for i, window in windows.iterrows():
            bl = Blink(
                window["window"],
                fps,
                window["closing"],
                window["opening"],
                window["max_start"], 
                prev_blink_frame=last_window["max_start"],
                perclos=window["perclos"])

            times = bl.find_times() | {"fps": fps}
            blinks.append(times)
            last_window = window.copy()

        blinks = pd.DataFrame(blinks)

        rdf = self.collect_training_data(blinks, label, t=t, test=test)

        if blink_label_file != None:
            return rdf, rdDA
        return rdf

    def collect_training_data(self, blinks0, label0, t=60, test=False):
        """ Take all the blinks of one context (like a video) and one common label (the entire video can only have one label). Prepares the data with all the blinks in the last t seconds getting analyzed. For every blink """

        blinks = pd.DataFrame(blinks0.copy())
        
        X = []
        for i,blink in blinks.iterrows():
            time = blink["start_time"]
            past_ts_blinks = blinks[blinks["start_time"].between(time - t, time+0.01)]
            X_row = self.prepare_data(past_ts_blinks)
            X.append(X_row)

        if test: # if this just collects data for testing instead of training
            return pd.DataFrame(X)

        # Original
        self.X_coll += X
        self.y_coll += [label0] * len(X)

        return len(X)

    #def collect_training_data(self, blinks0, label0, t=60):
    def collect_subject_data(self, blinks0, label0, t=60, subject=""):
        """ Take all the blinks of one context (like a video) and one common label (the entire video can only have one label). Prepares the data with all the blinks in the last t seconds getting analyzed. CURRENTLY UNUSED, FROM EXPERIMENTAL IMPLEMENTATION OF Ghoddoosian et al """

        blinks = pd.DataFrame(blinks0.copy())
        blinks = blinks.drop("start_time", axis=1)
        blinks["subject"] = subject
        blinks["label"] = label0
        # currently skip preparation of data -> trying scaling like Ghodoosian et al
        
        """X = []
        for i,blink in blinks.iterrows():
            time = blink["start_time"]
            past_ts_blinks = blinks[blinks["start_time"].between(time - t, time+0.01)]
            X_row = self.prepare_data(past_ts_blinks)
            X.append(X_row)"""

        # Original
        #self.X_coll += X
        #self.y_coll += [label0] * len(X)

        video_data = blinks
        #video_data = pd.DataFrame(X).drop("start_time")
        
        self.last_collected_subject[label0] = video_data

    def scale_current_subject(self):
        dic = self.last_collected_subject.copy()
        assert "00" in dic.keys(), f"Label 00 not in keys of self.last_collect_subject={dic.keys()}"

        d00 = dic["00"]
        div_index = len(d00)//3
        remaining_labels = len(d00) - div_index
        train = d00.iloc[:div_index] # first third of alert blinks like described in Ghodoosian et al

        scaler = StandardScaler()
        scaler.fit_transform(train)

        dic["00"] = d00.iloc[div_index:]
        remaining = pd.concat(dic.values())
        all_scaled = scaler.transform(remaining)
        all_scaled = pd.DataFrame(all_scaled, columns=remaining.columns)

        #print(remaining.head())
        #print(all_scaled.head())
        self.X_coll += all_scaled.to_dict("records")
        for k,v in dic.items():
            self.y_coll += [k]*len(v)
        #self.y_coll += [k*len(v) for k,v in dic.items()]

        # reset for the next subject
        self.last_collected_subject = {}

    def fit_collected(self, test_size=0, fix_train_size=None, pca_components=5):
        """ Takes all the data stored with collect_training_data(), splits into train/test sets (test_split in [0,1]) using sklearn's train_test_split. Alternatively, set fix_train_size:int to fix the number of training samples: Tries to select the same amount for each label class, adding up to exactly fix_train_size samples.

        If X and y that where passed to collect_training_data are already preselected test data, just pass test_size=0.

        Fits onto the the train data, returns the test data (X:pd.df, y:pd.df) and the accuracy score """

        X = pd.DataFrame(self.X_coll)
        y = pd.DataFrame(self.y_coll, columns=["label"])

        if fix_train_size != None:
            self.dprint(f"DD FC: found fix_train_size={fix_train_size}")

            if fix_train_size >= X.shape[0] - 10:
                # always
                self.dprint("DD FC: fix_train_size is larger than X+10 rows, returning empty")
                return np.nan, np.nan, np.nan

            assert pca_components <= fix_train_size, f"DD FC: There would be less training data rows than specified pca_components. This will raise an error in the fit() call. pca_components={pca_components} vs fix_train_size={fix_train_size}"

            fix_train_size = int(fix_train_size)

            test_size = X.shape[0] - fix_train_size
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        elif test_size != 0:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        else:
            # test_size == 0
            X_train, y_train = X, y
            X_test, y_test = pd.DataFrame(columns=X.columns), pd.DataFrame(columns=["label"])

        training_score = self.fit(X_train, y_train, pca_components=pca_components)
        return X_test, y_test, training_score

    def full_predict(self, blinks0):
        """ Takes a list/df of blinks and returns a single prediction """
        blinks = pd.DataFrame(blinks0.copy())
        blinks = blinks.drop("start_time", axis=1)

        # skip preparation -> Ghodoosian et al.
        X = pd.DataFrame(self.prepare_data(blinks))
        
        
        # subject specific scaling: assume all blinks are from the same subject
        div_index = len(blinks)//3
        train = blinks.iloc[:div_index] # first third of alert blinks like described in Ghodoosian et al

        scaler = StandardScaler()
        scaler.fit_transform(train)

        remaining = pd.concat(blinks.iloc[div_index:])
        X = scaler.transform(remaining)
        X = pd.DataFrame(X, columns=remainings.columns)
        
        # Ghoddoosian model: X_


        y = self.predict(X)
        return y

    def full_predict_ghoddoosian(self, blinks0):
        blinks1 = pd.DataFrame(blinks0.copy())
        blinks1 = blinks1.drop("start_time", axis=1)

        blinks = self.scaler.transform(blinks1)

        n_blinks = 30
        features = blinks.shape[1] # -2 because of subject and label
        X_ss = np.zeros((len(blinks), n_blinks, features))
        i = 0
        #for _, row in blinks.iterrows():
        for row in blinks:
            j = 0
            while j <= i % n_blinks and i+j < X_ss.shape[0]:
                X_ss[i+j,j,:] = row
                j += 1
            i += 1

        print(X_ss[:4,:,:])
        y_raw = self.clf(X_ss)
        y_classified = self.clf.classify_output(y_raw).numpy()
        print(y)
        return y


    def predict(self, X):
        """ From an iterable of prepared blinks (like a df) predicts the drowsiness state"""
        X = pd.DataFrame(X)

        assert (X.columns == self.X_columns).all(), f"DD PRED: feature columns of passed X dont match features from X in training: {X.columns} vs {self.X_columns}"

        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        y_pred = self.clf.predict(X_pca)
            

        #self.dprint(f"DD PRED: k{y_pred}: {type(y_pred)}")
        return y_pred

    def fit(self, X, y, pca_components=6, debug=True):
        
        # save parse X and y to DataFrames, store needed X columns
        X = pd.DataFrame(X.copy())
        y = pd.DataFrame(y.copy()).to_numpy().flatten()
        #self.dprint(f"DD FIT: X has columns {X.columns}")
        self.dprint(f"DD FIT: X has {X.shape[0]} rows")
        self.dprint(f"DD FIT: X.columns={X.columns}")
        self.X_columns = X.columns

        assert len(X.columns) >= pca_components, "There are not enough columns in X for the PCA."

        # 1. determine the number of classes and neighbors
        n_classes = len(np.unique(y))
        self.dprint(f"DD FIT: found {n_classes} classes in labels") 

        n_neighbors = min(X.shape[0], 10)
        self.dprint(f"DD FIT: chose n_neighbors={n_neighbors}")

        # 2. setup trainable steps
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=pca_components)
        self.clf = KNeighborsClassifier(n_neighbors=n_neighbors)


        # 2.5, Ghoddoosian
        """self.clf = GhoddoosianModel(L=40, H=32, L1=16, L4=8, delta=1.253) # guesses and delta from literature"""


        # 3. actually fit the models
        #self.dprint(f"DD FIT: X has ")
        # X_scaled = self.scaler.fit_transform(X.copy())
        X_scaled = self.scaler.fit_transform(X)#.copy().drop(["label", "subject"], axis=1))
        X_pca = self.pca.fit_transform(X_scaled)
        self.clf.fit(X_pca, y)

        """# 3.5 Ghoddoosian
        X_g = pd.DataFrame(X_pca, columns=X.columns[:-2])
        #print(X.columns)
        X_g["subject"] = X["subject"]
        X_g["state"] = X["label"]

        y_g = np.array([int(l) for l in X["label"]])

        # prepare training data for keras model: append to thirty blink events each
        n_blinks = 30
        features = X_g.shape[1] - 2 # -2 because of subject and label
        X_tf = np.zeros((0, n_blinks, features))
        for subject, subject_df in X_g.groupby("subject"):
            for state, state_df in subject_df.groupby("state"):
                X_ss = np.zeros((len(state_df), n_blinks, features))
                i = 0
                for _, row in state_df.iterrows():
                    j = 0
                    while j <= i % n_blinks and i+j < X_ss.shape[0]:
                        X_ss[i+j,j,:] = row.to_numpy()[:-2]
                        j += 1
                    i += 1

                X_tf = np.vstack((X_tf, X_ss))

        print(f"FIT X_tf.shape={X_tf.shape}")
        print(f"FIT: starting Ghoddoosian model training")

        X_train, X_test, y_train, y_test = train_test_split(X_tf.astype(np.float32), y_g.astype(np.float32), test_size=0.2)
        history = self.clf.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=80,
            batch_size=64
        )

        print("FIT HISTORY:", history)

        val_loss = self.clf.evaluate(X_test, y_test)
        print(f"FIT FINISHED, val_loss={val_loss}")
        return 0"""

        # 4. eval
        training_score = self.clf.score(X_pca, y)
        self.dprint(f"DD FIT: Training score: {training_score}")
        return training_score

    def prepare_data(self, blinks, get_dict=True, features=[
            "closing", 
            "closed", 
            "opening", 
            #"difference", 
            "av_ratio",
            "prev_time",
            "amplitude",
            "avint",
            "perclos",
            #"peropening"
        ]):
        """ Takes a list/df of blinks and calculates the statistic attributes (mean and std) for each feature. Blinks can be analysed using Blink2.Blink.find_times(). Specify the features to keep in features param (list of str).
        
        :param pd.DataFrame blinks: blinks with features
        :returns: 
        """
        out = {}
        blinks = pd.DataFrame(blinks)

        #self.dprint(f"DD PD: passed {blinks.shape[0]} blinks to prepare_data")

        for feature in features:
            assert feature in blinks.columns, f"{feature} not in {blinks.columns}"

            out[feature + "-mean"] = np.mean(blinks[feature])
            out[feature + "-std"] = np.std(blinks[feature])
            
        #print("Output of parser:", out)
        if get_dict:
            return out

        return list(out.values())

#%% LEGACY OLD METHODS
    
    def predict_old(self, it_blinks):
        """ From an iterable of prepared blinks (like a df), calculates the statistic features as specified in self.prepare_data and predicts the drowsy state"""
        X_prep = []
        if not is_prepped:
            for blinks in it_blinks:
                X_prep.append(self.prepare_data_2(blinks))
        else:
            X_prep = it_blinks

        out = []
        for blinks in X_prep:
            X_scaled = self.scaler.transform(blinks)
            X_pca = self.pca.transform(X_scaled)
            #X_pca = [np.max(X_scaled, axis=0), np.min(X_scaled, axis=0)]
            #y = self.clf.predict(X_pca)
            #print(y)
            
            probs = self.clf.predict_proba(X_pca)

            # remove too small probabilities
            probs[probs < 0.7] = 0

            # add up probs for each class relative to its proportion
            pooled_probs = np.sum(probs, axis=0)
            clas = self.classes[np.argmax(pooled_probs)]
            out.append(clas)

            #print(clas)

        return np.array(out)

    def fit_old(self, df, y_col="kss", save="", pca_components=6, knn_classes=2, n=5):
        
        """ Receive blinks and labels as a dataframe. Trains the Scaler, PCA, and kNN. Written for training on the (preparsed) UTA-RLDD dataset. df contains metrics of each blink, the label (kss value) and the subject number (1-60) """
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=pca_components)
        self.clf = KNeighborsClassifier(n_neighbors=knn_classes)

        self.classes = sorted(list(df[y_col].unique()))
        print("detected classes:", self.classes)

        X_raw, y = self.df_to_X_y_2(df, train=True)
        #print("Raw", np.sum(np.isnan(X_raw)))
        X_scaled = self.scaler.fit_transform(X_raw)
        #print("Scaled", np.sum(np.isnan(X_scaled)))
        try:
            X_pca = self.pca.fit_transform(X_scaled)
            #X_pca = X_scaled
        except Exception as e:
            print("NaN in X_scaled:", np.sum(np.isnan(X_scaled)))
            #print(np.array2string(X_scaled, max_line_width=200))
            #return
            raise ValueError("AA")

        self.clf.fit(X_pca, y)

        training_score = self.clf.score(X_pca, y)
        print("Training score:", training_score)
        return training_score

    def df_to_X_y(self, df0, n=5, y_col="kss"):
        """ Parse a dataframe to an X and y matrix/df """
        X = []
        df = df0.copy()
        #print(df["subject"].unique())
        for subject in df["subject"].unique():
            collection = [0]*n
            for i,rowit in enumerate(df[df["subject"] == subject].iterrows()):
                row = rowit[1]
                # enumerate, as the row index can be old
                collection[i%n] = row.to_dict()
                if i >= (n-1):
                    #print(collection)
                    df2 = pd.DataFrame(collection)#.T
                    #print(df)
                    #print(df.columns)
                    prepped = self.prepare_data(df2, get_dict=True)
                    X.append(prepped)
                else:
                    df2 = pd.DataFrame([i for i in collection if type(i) != int])#.T
                    #print(df)
                    #print(df.columns)
                    prepped = self.prepare_data(df2, get_dict=True)
                    X.append(prepped) 
        X = pd.DataFrame(X)#, columns=X[0].keys())
        #print(X.head())
        if y_col in df.columns:
            return X, df[y_col].to_list()
        else:
            print("Column with labels " + str(y_col) + " not found in columns of the passed dataframe " + str(df.columns))
            return X

    def prepare_data_2(self, blinks, get_dict=False, features=[
            "closing", 
            "closed", 
            "opening", 
            "difference", 
            "av_ratio",
            "prev_time",
            "amplitude"
        ], show=False):
        """ Takes a list of blinks and calculates the statistic attributes (mean and std) for each feature 
        
        :param pd.DataFrame blinks: blinks with features
        """
        out = {}
        if show: print(blinks)
        for blink in blinks:
            for k in blink.copy().keys():
                if k not in features: del blink[k]

            #blink["difference"] = 1/blink["difference"]


        if get_dict:
            return blinks

        return [list(blink.values()) for blink in blinks]

    def df_to_X_y_2(self, df0, n=5, y_col="kss", train=False, show=False, video=False):

        """ Returns a list of list of blinks. If train=True, returns X as a list of prepared blinks (single) """
        X = []

        # list of subjects with videos in weird file formats
        df = df0.copy()[(df0["subject"] != 41) & (df0["subject"] != 46) & (df0["subject"] != 39)]

        y = [] if video else df[y_col].to_list() 

        if train: 
            n=1

        for subject in df["subject"].unique():
            if str(subject) in ["41", "46", "39"]:
                print(subject)
                continue 
            
            for kss in df["kss"].unique():
                # This iterates over every video in the dataset
                video_df = df[(df["subject"] == subject) & (df["kss"] == kss)]

                #print(subject, kss, video_df.shape)
                if not train and video: n = video_df.shape[0] # collect everythin from the video into 

                collection = [0]*n
                for i,rowit in enumerate(video_df.iterrows()):
                    row = rowit[1]
                    #print("SASDSDS")
                    # enumerate, as the row index can be old
                    collection[i%n] = row.to_dict()

                    if not video:
                        if i >= (n-1):
                            df2 = collection
                        else:
                            df2 = [i for i in collection if type(i) != int]
                        prepped = self.prepare_data_2(df2, get_dict=False, show=show)
                        
                        if train:
                            X.append(prepped[0])
                        else:
                            X.append(prepped)

                if video:
                    X.append(self.prepare_data_2(collection))
                    y.append(kss)

        return X, y


