#!/bin/bash

video=0-56

datasetPath="[your dataset path here to UTA_RLDD (with all in one folder)]"

# inference -> animation -> inference
#deactivate
source ~/anaconda3/etc/profile.d/conda.sh 
conda activate fp-env
python elablink -y -d -e 500 -s paper/benchmarks/replication/UTA_RLDD_${video}.json ${datasetPath}/${video}.mp4

deactivate
source ./blender/bpy_venv/bin/activate
python blender/dataset_generator.py --read paper/benchmarks/replication/UTA_RLDD_${video}.json -f UTA_RLDD_${video} blender/scenes paper/benchmarks/replication
#config: fps=30, forcename=UTA_RLDD_10-56, camera_only=True, direct={}

deactivate
conda activate fp-env
python elablink -s paper/benchmarks/replication/UTA_RLDD_${video}_rep.json paper/benchmarks/replication/UTA_RLDD_${video}-ELA60-alert-30-0.mp4