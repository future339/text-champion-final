"""Train on the rows the scorer scores.

How the subnet scores an instruct or chat task (validator/evaluation/evaluators/instruct_text.py,
validator/evaluation/common.py, validator/assets/test_axolotl.yml):

  * the held-out rows are tokenised with a fixed window: `sequence_len: 4096`, lowered to
    ceil(max_position_embeddings / 2) when the model's context is shorter than twice that;
  * a held-out row longer than the window is DROPPED, not truncated;
  * every row that is left counts the same (mean over rows of the row's mean token loss).

So a row longer than the window is a kind of row that never reaches the score. The stock length rule of this
trainer (adaptive_max_length.compute_max_length) follows the dataset instead: max(p99, 2 x p50) x 1.1, up to the
model's own context. On long-tailed chat data that is far above the window. Measured on the continuous chat task
of the 2026-11-23 tournament (47,254 training conversations, Qwen3-8B tokenizer):

    stock length rule      18,432 tokens
    scorer window           4,096 tokens
    rows above the window   4,814 (10.2%) - they hold 51.5M of the 85.6M training tokens (60.1%)
    held-out rows dropped   250 of 2,430, the same share

With the stock rule most of the time budget trains on conversations of a kind that is never scored, the dev split
(used for checkpoint choice, averaging and early stop) is judged on them too, and the batch is shrunk 9x to fit
18k-token sequences.

This module makes the training length follow the scorer:

  * chat rows above the window leave the training and dev sets (tokenize_chat_row drops whole conversations
    above the length it is given, so no half conversations are trained);
  * instruct rows above the window are cut to the window from the left, which keeps the answer (unchanged
    behaviour of native_tokenize.tokenize_row, now at the scorer's length);
  * the dev split therefore holds only rows of the scored kind.

The window is computed from the task model's config with the scorer's own rule, nothing is hard-coded per model.
"""
import math
from dataclasses import dataclass
from typing import Optional

import release_defaults

SCORER_SEQUENCE_LEN = 4096  # validator/assets/test_axolotl.yml


def scorer_window(model_max_positions: Optional[int]) -> int:
    """The scorer's window for this model: _load_and_update_evaluation_config in the validator."""
    if model_max_positions and model_max_positions < 2 * SCORER_SEQUENCE_LEN:
        return int(math.ceil(model_max_positions / 2))
    return SCORER_SEQUENCE_LEN


@dataclass
class TrainingLength:
    length: int            # sequence length to tokenise and train at
    window: int            # the scorer's window for this model
    planned: Optional[int]  # what the dataset-driven rule asked for (None: no stats)
    capped: bool           # True when the scorer's window, not the dataset, set the length

    def describe(self) -> str:
        planned = "no stats" if self.planned is None else str(self.planned)
        verdict = "capped at the scorer window" if self.capped else "not capped"
        return f"[scored_rows] length={self.length} (dataset rule {planned}, scorer window {self.window}: {verdict})"


def enabled() -> bool:
    return release_defaults.raw("SN56_SCORED_WINDOW").strip().lower() not in ("0", "false", "no", "off")


def training_length(planned: Optional[int], model_max_positions: Optional[int],
                    fallback: int = 2048, median: Optional[float] = None) -> TrainingLength:
    """Length to train at: the dataset-driven length, never above what the scorer keeps.

    `median` is the dataset's median row length. When it is above the window, the cap would leave few or no rows, and
    the scorer itself retries with a longer window when none survive, so the dataset rule stays in charge."""
    window = scorer_window(model_max_positions)
    wanted = int(planned) if planned and planned > 0 else int(fallback)
    if not enabled() or (median is not None and float(median) > window):
        return TrainingLength(length=wanted, window=window, planned=planned, capped=False)
    length = min(wanted, window)
    return TrainingLength(length=length, window=window, planned=planned, capped=length < wanted)


def share_above(lengths: list, window: int) -> dict:
    """Rows and tokens above the window, for the log: how much of the data is of the never-scored kind."""
    rows = len(lengths)
    tokens = sum(lengths)
    above = [n for n in lengths if n > window]
    return {
        "rows": rows,
        "rows_above": len(above),
        "row_share_above": (len(above) / rows) if rows else 0.0,
        "tokens": tokens,
        "tokens_above": sum(above),
        "token_share_above": (sum(above) / tokens) if tokens else 0.0,
    }
