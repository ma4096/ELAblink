#!/bin/bash
# Script for performing ELA inference on the entire UTA-RLD dataset
# Replace directory path with the path where your dataset is saved
# 
# Always opens two threads, as the ELAblink itself is not really multithreaded and I have a lot of CPU cores :)

directory="[Path to the DMD dataset with all videos in one folder]"

# number of parallel workers
parallel=8

#for filename in "$directory"/*; do
#echo "${filename}"
#fileroot=${filename##*/}
#name=${fileroot%.*}
#new_file=./paper/drowsiness/uta_rldd_inferences/${name}.json 
#if [ -f new_file ]; then
#	echo "File already exists: ${new_file}"
#else
#	echo "File not existing, starting inference"
#	touch ${new_file} # create the file before starting the inference to mark the file being worked on
#	python elablink -y -s ${new_file} ${filename} &
#fi
#done

array=( $(ls -d $directory/*) ) 

export UTILSLOOPSTATSOFF=1 # deactivate LoopStats output from utils_external library

echo "$array"
for ((i = 0 ; i < ${#array[@]} ; i = i + ${parallel})); do
	SECONDS=0

	for ((j = 0 ; j < ${parallel} ; j++)); do
		file1=${array[(( i + j ))]}
			
		fileroot1=${file1##*/}
		name1=${fileroot1%.*}
		new_file1=./paper/blinks/dmd_inferences/${name1}.json 
	
		if [ -f ${new_file1} ]; then
			echo "Already exists ${new_file1}"
		else
			if [ "${file1: -4}" == ".mp4" ]; then
				echo "Starting inference ${new_file1}"
				touch $new_file1
				python elablink -y -s ${new_file1} ${file1} &
			else
				echo "File not mp4"
			fi
		fi
	done

	wait # wait for the background processes to finish
	duration=$SECONDS
	echo "It took $((duration))s for these inferences: ${i}/${#array[@]} to $((i + parallel))/${#array[@]}"

done
