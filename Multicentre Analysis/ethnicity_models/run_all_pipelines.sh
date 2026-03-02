#!/bin/bash
# Run all fresh ethnicity model pipelines in the background
# Results will be saved to analysis/Results_Adjusted_Fresh_* and Results_Unadjusted_Fresh_*

cd /home/eshere/ai4ivf

LOGDIR="analysis/ethnicity_models/logs"
mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting all fresh ethnicity model pipelines..."
echo "Logs will be saved to $LOGDIR"
echo ""

# Launch all pipelines in background with nohup

# LR Pipelines
nohup python analysis/ethnicity_models/MICE_pipeline_lr_unadj.py > "$LOGDIR/lr_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_lr.py > "$LOGDIR/lr_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr.py (PID: $!)"

# Rates Pipelines
nohup python analysis/ethnicity_models/MICE_pipeline_lr_rates_unadj.py > "$LOGDIR/lr_rates_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_lr_rates.py > "$LOGDIR/lr_rates_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates.py (PID: $!)"

# Implant Pipelines
nohup python analysis/ethnicity_models/MICE_pipeline_implant_unadj.py > "$LOGDIR/implant_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_implant.py > "$LOGDIR/implant_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant.py (PID: $!)"

# POI Pipelines
nohup python analysis/ethnicity_models/MICE_pipeline_poi_unadj.py > "$LOGDIR/poi_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_poi_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_poi.py > "$LOGDIR/poi_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_poi.py (PID: $!)"

echo ""
echo "All pipelines launched in background."
echo "Check progress with: tail -f $LOGDIR/*.log"
echo "Check running processes with: ps aux | grep MICE_pipeline"
