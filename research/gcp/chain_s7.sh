#!/bin/bash
# Hands the live VM from run_all.sh to run_s7.sh: waits until the run_all.sh process ($1) has exited (it schedules a
# shutdown as its last step), cancels that shutdown, sets a 3-hour guard, then runs run_s7.sh.
set -u
W=$HOME/work; cd $W; PID=$1; BUCKET=$2
echo "$(date) watching pid $PID: $(ps -o args= -p $PID)"
while kill -0 $PID 2>/dev/null; do sleep 15; done
[ -e out/ALL_DONE ] || { echo "$(date) run_all.sh ended without ALL_DONE; not starting"; exit 1; }
sleep 5
sudo shutdown -c; sudo shutdown -h +180; echo "$(date) shutdown moved to +180 min"
bash run_s7.sh "$BUCKET"
