import os

DEFAULTS = {
    "SN56_BATCH_STEP_DOWN": "1",   # 64+ rows at 0.90 of peak -> the 0.85 rung if it keeps >= 32 rows: 12/07 R1 1.41375 -> 1.40481
    "SN56_LARGE_NO_REPAIR": "1",   # no pruned-weight repair boost for instruct models >= 4B params: 12/07 R3 Hermes-7B 1.61949 -> 1.61714
    "SN56_LARGE_DIV_REPEAT": "0",  # 1: keep repeating div_batch members on 2-GPU instruct models >= 4B params
    "SN56_LARGE_NO_RMS": "0",      # 1: no RMS-loss soup members for instruct models >= 4B params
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
    "SN56_SCORED_WINDOW": "1",    # train only up to the length the scorer keeps (56-gradient)
    "SN56_PROMPT_TARGETS": "0",   # 1 = the old random prompt-token targets on long-prompt data
    "SN56_REPLICA_SOUP": "0",     # one trainer per GPU on two-GPU instruct/chat tasks; off until replayed on 2xH100
}


def raw(name: str) -> str:
    return os.environ.get(name, DEFAULTS[name])
