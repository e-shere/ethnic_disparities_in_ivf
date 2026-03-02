#!/bin/bash
# Run all frozen ethnicity model pipelines in the background
# Results will be saved to analysis/Results_Adjusted_Frozen_* and Results_Unadjusted_Frozen_*

cd /home/eshere/ai4ivf

LOGDIR="analysis/frozen_ethnicity_models/logs"
mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting all frozen ethnicity model pipelines..."
echo "Logs will be saved to $LOGDIR"
echo ""

# Launch all pipelines in background with nohup
nohup python analysis/frozen_ethnicity_models/MICE_pipeline_lr_unadj.py > "$LOGDIR/lr_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_unadj.py (PID: $!)"

nohup python analysis/frozen_ethnicity_models/MICE_pipeline_lr_adj.py > "$LOGDIR/lr_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_adj.py (PID: $!)"

nohup python analysis/frozen_ethnicity_models/MICE_pipeline_lr_rates_unadj.py > "$LOGDIR/lr_rates_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates_unadj.py (PID: $!)"

nohup python analysis/frozen_ethnicity_models/MICE_pipeline_lr_rates_adj.py > "$LOGDIR/lr_rates_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates_adj.py (PID: $!)"

nohup python analysis/frozen_ethnicity_models/MICE_pipeline_implant_unadj.py > "$LOGDIR/implant_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant_unadj.py (PID: $!)"

nohup python analysis/frozen_ethnicity_models/MICE_pipeline_implant_adj.py > "$LOGDIR/implant_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant_adj.py (PID: $!)"

echo ""
echo "All pipelines launched in background."
echo "Check progress with: tail -f $LOGDIR/*.log"
echo "Check running processes with: ps aux | grep MICE_pipeline"
