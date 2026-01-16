# Generate the ELA outputs for all videos in this folder and save them here
# Call from ~/Documents/GitHub/ELAblink directory

for i in {0..5};
do
    n=$((20*$i))
    echo $i
    # horizontal scans
    python elablink -y -s paper/benchmarks/angle_sweep/ELA$n-measured.json paper/benchmarks/angle_sweep/angle_sweep-ELA$n-alert-15-$i.mp4

    # vertical scans
    python elablink -y -s paper/benchmarks/angle_sweep/ELA$n\_vertical-measured.json paper/benchmarks/angle_sweep/angle_sweep_vertical-ELA$n-alert-15-$i.mp4
done