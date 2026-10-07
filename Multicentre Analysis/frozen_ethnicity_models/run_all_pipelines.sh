#!/bin/bash
# Launch the frozen-cycle ethnicity pipelines in the background.
# Output: analysis/Results_{Adjusted,Unadjusted}_Frozen_<DDMMYYYY>_<partner|nopartner>

cd /home/eshere/ai4ivf

export FROZEN_DATA_PATH="/home/eshere/ai4ivf/data/Frozen_AllClinics_04082026.pkl"

# 1 = restrict both arms to couples whose partner ethnicity is one of the four
# groups and add it as a covariate in the adjusted models; 0 = neither.
export INCLUDE_PARTNER_ETHNICITY="0"

# one LightGBM thread per process: the frames are small and the pipelines run in parallel
export MICE_NUM_THREADS="1"

if [ ! -f "$FROZEN_DATA_PATH" ]; then
    echo "ERROR: dataset not found: $FROZEN_DATA_PATH" >&2
    exit 1
fi

case "$INCLUDE_PARTNER_ETHNICITY" in
    0|1) ;;
    *) echo "ERROR: INCLUDE_PARTNER_ETHNICITY must be 0 or 1, got '$INCLUDE_PARTNER_ETHNICITY'" >&2; exit 1 ;;
esac

LOGDIR="analysis/frozen_ethnicity_models/logs"
mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting all frozen ethnicity model pipelines..."
echo "Dataset: $FROZEN_DATA_PATH"
echo "Include partner ethnicity: $INCLUDE_PARTNER_ETHNICITY"
echo "LightGBM threads per process: $MICE_NUM_THREADS"
echo "Logs will be saved to $LOGDIR"
echo ""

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
