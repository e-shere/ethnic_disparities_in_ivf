#!/bin/bash
# Launch the fresh-cycle ethnicity pipelines in the background.
# Output: analysis/Results_{Adjusted,Unadjusted}_Fresh_<DDMMYYYY>_<marker>_<partner|nopartner>

cd /home/eshere/ai4ivf

export IVF_DATA_PATH="/home/eshere/ai4ivf/data/UK_First_Fresh_04082026.pkl"

# 1 = restrict both arms to couples whose partner ethnicity is one of the four
# groups (~13,200 of 17,400 cycles) and add it as a covariate in the adjusted
# models; 0 = neither (all ~17,400 cycles).
export INCLUDE_PARTNER_ETHNICITY="0"

# ovarian reserve covariate in the adjusted models: afc (final_afc_total >= 1,
# ~10,400 of 17,400 cycles observed) or amh (adj_amh >= 0, ~6,800 observed)
export OVARIAN_RESERVE_MARKER="afc"

# one LightGBM thread per process: the frames are small and the pipelines run in parallel
export MICE_NUM_THREADS="1"

if [ ! -f "$IVF_DATA_PATH" ]; then
    echo "ERROR: dataset not found: $IVF_DATA_PATH" >&2
    exit 1
fi

case "$INCLUDE_PARTNER_ETHNICITY" in
    0|1) ;;
    *) echo "ERROR: INCLUDE_PARTNER_ETHNICITY must be 0 or 1, got '$INCLUDE_PARTNER_ETHNICITY'" >&2; exit 1 ;;
esac

case "$OVARIAN_RESERVE_MARKER" in
    afc|amh) ;;
    *) echo "ERROR: OVARIAN_RESERVE_MARKER must be afc or amh, got '$OVARIAN_RESERVE_MARKER'" >&2; exit 1 ;;
esac

LOGDIR="analysis/ethnicity_models/logs"
mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting all fresh ethnicity model pipelines..."
echo "Dataset: $IVF_DATA_PATH"
echo "Include partner ethnicity: $INCLUDE_PARTNER_ETHNICITY"
echo "Ovarian reserve marker: $OVARIAN_RESERVE_MARKER"
echo "LightGBM threads per process: $MICE_NUM_THREADS"
echo "Logs will be saved to $LOGDIR"
echo ""

nohup python analysis/ethnicity_models/MICE_pipeline_lr_unadj.py > "$LOGDIR/lr_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_lr.py > "$LOGDIR/lr_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_lr_rates_unadj.py > "$LOGDIR/lr_rates_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_lr_rates.py > "$LOGDIR/lr_rates_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_lr_rates.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_implant_unadj.py > "$LOGDIR/implant_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_implant.py > "$LOGDIR/implant_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_implant.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_poi_unadj.py > "$LOGDIR/poi_unadj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_poi_unadj.py (PID: $!)"

nohup python analysis/ethnicity_models/MICE_pipeline_poi.py > "$LOGDIR/poi_adj_$TIMESTAMP.log" 2>&1 &
echo "Started: MICE_pipeline_poi.py (PID: $!)"

echo ""
echo "All pipelines launched in background."
echo "Check progress with: tail -f $LOGDIR/*.log"
echo "Check running processes with: ps aux | grep MICE_pipeline"
