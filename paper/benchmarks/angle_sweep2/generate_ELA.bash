# Generate the ELA outputs for all videos in this folder and save them here
# Call from ~/Documents/GitHub/ELAblink directory

export UTILSLOOPSTATSOFF=1

for i in {0..10};
do
    n=$((10*$i))
    echo $i
    # horizontal scans
    python elablink -y -s paper/benchmarks/angle_sweep2/horizontal-ELA$n-measured.json paper/benchmarks/angle_sweep2/horizontal-ELA$n.0-alert-15-$i.mp4 &

    # vertical scans
    python elablink -y -s paper/benchmarks/angle_sweep2/vertical-ELA$n-measured.json paper/benchmarks/angle_sweep2/vertical-ELA$n.0-alert-15-$i.mp4 &

    wait
done