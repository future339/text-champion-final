import os

DEFAULTS = {
    "SN56_RESTORE_SCALING": "1",
    "SN56_DEPTH_FIRST": "1",
    "SN56_A0_SHRINK": "1",
    "SN56_STOP_TO_DECAY": "0",
    "SN56_LR_DIVERGE_RESCUE": "1",
    "SN56_MEMBER_TOL": "1",
    "SN56_EE_PRICED": "0",
    "SN56_PACKED_FILL": "1",
    "SN56_PRECISE_WRITEBACK": "carry",
    "SN56_CARRY_LR_CAL": "1",
    "SN56_LR_COLDEDGE_FUND": "1",
    "SN56_FP32_MASTER": "1",
    "SN56_MASTER_COMPACT": "0",
    "SN56_DEALCAL": "1",
    "SN56_EVAL_PHASE_DEALIAS": "1",
    "SN56_LOGIT_CALIB": "1",   # v8.4: on again with a 2x paired-SE gate and a finer grid (M7 had it off: v6.5's 1x SE
                               # gate kept a noise temperature on Llama-1B-Instruct; MiniCPM5-1B gained)
    "SN56_COVERAGE_CLOCK": "1",
    "SN56_TOKEN_BUDGET": "1",
    "SN56_LR_ALLDIVERGE_FIX": "1",
    "SN56_FP32_OOM_FIX": "1",
    "SN56_SB_REJECT_RESCUE": "1",
    "SN56_A0_COSINE": "0",
    "SN56_PHI_RTN_COSINE": "1",
    "SN56_LR_MUP_RMS": "1",
    "SN56_HALF_BATCH": "1",    # v8.5: half the rows per step on single-GPU non-big-data tasks (11-23 round winner)
    "SN56_HALF_BATCH_MIN_ROWS": "4",  # v8.6: never halve below 4 rows per step (4 -> 2 lost on Qwen2/RAG)
    "SN56_CAUTIOUS": "0",      # cautious AdamW on the fp32-master rule (A/B on the R2 replay before turning it on)
    "SN56_DPO_SCALE": "1",
    "SN56_DPO_MULTI_GPU_MEMBERS": "1",
}


def raw(name: str) -> str:
    return os.environ.get(name, DEFAULTS[name])
