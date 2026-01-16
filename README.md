# ELAblink
This repository contains all code and extra resources for the paper "Blinking Beyond EAR: A Stable Eyelid Angle Metric for Driver Drowsiness Detection and Data Augmentation" (https://arxiv.org/abs/2511.19519) accepted for IEEE IV26. 

Eyelid angle (ELA) describes the angle between to eyelids of an eye and is used to detect blinks in a video. We also use it to infer the drowsiness state of a person, especially for in-cabin scenarious. As it describes the real angle between two planes, it can easily be used in synthetic data generation.

![Example of ELA inference on synthetic data](https://raw.githubusercontent.com/ma4096/ELAblink/main/docs/images/demo-synthetic.gif)

## Contents
The code is mostly split into three parts:
- `paper`: most experiments that are done in the paper have their original jupyter-notebooks in here.
    - A lot of experiments that did not work out or did not fit into the paper are also placed here. They are noted as such in their markdown.
- `elablink`: the main implementation to infer the ELA value for each frame of a video. In post processing, it also detects blinks.
    - See the help page by running `python elablink -h` from the root directory of this repo
    - This can also be installed as a package (from the root: `pip install -e .` and maybe `conda develop .`), see `pyproject.toml`.
- `blender`: contains the pipeline for generating synthetic video data using generated (or saved) ELA signals.

Except for the elablink system, most stuff can't be simply installed and run. A lot of the `paper` resources are from the datasets mentioned in the paper, which you would need to download. The `blender` pipeline depends on Blender being installed and working (!).

## Workflow
- To replicate the results from our paper, you need to download the mentioned datasets.
- Let `elablink` run over the entire dataset and save it in a compiled (all in one folder) manner.
    - Oftentimes, the directories mentioned in the according experiment notebook contain bash scripts, that do most of the heavy lifting like calling `elablink` and the blender pipeline. You sometimes have to edit them to have the correct path to your dataset.
    - See `elablink` help page for details
- If aplicable, also create the videos needed using the `blender` pipeline.
- Follow the notebooks in the `paper` directory. Every notebook has the relevant paper section mentioned, they should mostly work out of the box.

## Credits
- The model used in our example blender scene is Claussel, Yamoylse: "Yamoylse 3D Model" under CC-BY-4.0 (https://sketchfab.com/3d-models/yamoylse-3d-model-download-version-3c00bd471c264652973319f1025fe116), downloaded 7/18/2025. (Also mentioned in the papers bibliography)

## Funding information
- This research was partially funded by the Research Internships in Science
and Engineering (RISE) Worldwide grant from the German Academic
Exchange Service (DAAD).
- The Australian Research Council provided financial support for this
project through the Australian Research Council Industrial Transformation
Training Centre for Automated Vehicles in Rural and Remote Regions
(IC230100001).
