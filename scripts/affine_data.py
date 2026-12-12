"""Affine GRPO task: detection, grading and the rejection-sampling SFT set built from the given rollouts.

The validator's Affine GRPO task (G.O.D `create_affine_grpo_task`) is a GrpoTask whose dataset type names a rollout
column (`field_rollouts`) and/or a reference-trace column (`field_sft`), plus a `system_prompt`. Train rows are
`{prompt, extra_data (JSON string with the gold "answer"), rollouts: [{output, reward, ...}], sft: [{output, ...}]}`.
It is scored per model ("absolute" scoring): vLLM samples 4 completions per test prompt with thinking on (temperature
1.0, top_p 0.95, top_k 20, at most 32768 new tokens; a sample repeating one 48-token sequence 10 times is stopped and
scores 0) and the math reward grades the last \\boxed{} after the last </think> against the gold answer. Higher mean
reward is better; there is no loss term.

Rollout rewards are the build's own (Affine's math-verify reward, the task's reward function); prep keeps them and grades
only what carries no reward (reference traces, a rollout without one), in worker processes. A rollout or trace can be
longer than the evaluation cap or the context window, i.e. cut off: only traces whose reasoning is closed are trained on.

Online GRPO with 8k-token reasoning on a 9B model does not fit the time budget, so this task trains on what the rows
already carry: correct rollouts and verified reference traces (rejection-sampling fine-tuning), weighted towards
prompts the rollouts got partly right, shortest correct traces first (a capped sample scores 0).

Pure Python (no torch): importable by the prep step and by tests.
"""
import json
import os
import random
import re
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable
from typing import Optional

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# Defaults; every one can be overridden from the environment (SN56_AFFINE_*).
DEFAULTS = {
    "MAX_OUTPUT_CHARS": 24000,      # ~7.3k tokens at ~3.3 chars/token: fits max_length (8448) with the prompt
    "PER_MIXED": 2,                 # correct traces kept per prompt the rollouts got partly right
    "PER_UNSOLVED": 2,              # verified reference traces kept per prompt no rollout solved
    "PER_SOLVED": 1,                # traces kept per prompt every rollout solved
    "PER_UNKNOWN": 1,               # traces kept per prompt without rollouts (reference traces only: difficulty unknown)
    "SOLVED_SHARE": 0.30,           # cap on the solved and unknown prompts' share of the train examples
    "DEV_PROMPTS": 64,              # held-out prompts: dev loss and the generation guard
    "MAX_TRAIN_EXAMPLES": 24000,
    "SEED": 1234,
    "GRADE_SECONDS": 420.0,         # wall-clock cap on task-reward grading in prep; boxed equality after it
    "GRADE_PROCESSES": 16,          # grading worker processes (bounded by the CPUs this process may use)
    "AUDIT_ROLLOUTS": 256,          # rollouts with a given reward re-graded only to log the disagreement rate
}


def _cfg(name: str):
    default = DEFAULTS[name]
    raw = os.environ.get(f"SN56_AFFINE_{name}", "").strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        return default


def is_affine_task(dataset_type: Optional[dict]) -> bool:
    """The validator's rule (grpo_requires_absolute_scoring): a GRPO task with a rollout or SFT column."""
    if not isinstance(dataset_type, dict):
        return False
    if os.environ.get("SN56_AFFINE_DISABLE", "").strip() in ("1", "true", "yes"):
        return False
    return bool(dataset_type.get("field_rollouts") or dataset_type.get("field_sft"))


# ---------------------------------------------------------------- answer text, same rules as the evaluator

def final_answer_text(text: str) -> str:
    """Text after the LAST </think>, or the whole completion when it has none (evaluator's answer_text)."""
    _, close, after = (text or "").rpartition(THINK_CLOSE)
    return after if close else (text or "")


def _balanced(text: str, start: int) -> Optional[str]:
    depth, i = 1, start
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def last_boxed(text: str) -> Optional[str]:
    """Content of the last balanced \\boxed{...} in text, or None."""
    opening = "\\boxed{"
    start = text.rfind(opening)
    while start != -1:
        content = _balanced(text, start + len(opening))
        if content is not None:
            return content
        start = text.rfind(opening, 0, start)
    return None


def count_boxed(text: str) -> int:
    return len(re.findall(r"\\boxed\{", text or ""))


def _norm_answer(s: str) -> str:
    s = (s or "").strip().strip("$").strip()
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[,;:! ]|\\left|\\right|\s+", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    return s.rstrip(".")


def parse_json_cell(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def row_answer(row: dict, extra_column: Optional[str]) -> Optional[str]:
    for col in [c for c in (extra_column, "extra_data", "extra") if c]:
        if col in row:
            extra = parse_json_cell(row.get(col))
            if isinstance(extra, dict) and extra.get("answer") is not None:
                return str(extra["answer"])
    return None


def _as_list(value: Any) -> list:
    value = parse_json_cell(value)
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _trace_text(item: Any) -> Optional[str]:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("output", "completion", "response", "text", "content"):
            if isinstance(item.get(key), str):
                return item[key]
        msgs = item.get("messages")
        if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict):
            return msgs[-1].get("content") if isinstance(msgs[-1].get("content"), str) else None
    return None


def _trace_reward(item: Any) -> Optional[float]:
    if isinstance(item, dict):
        for key in ("reward", "score", "rewards"):
            v = item.get(key)
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
                return float(sum(v)) / len(v)
    return None


# ---------------------------------------------------------------- prompt rendering (tokenizer duck-typed)

def render_prompt(tokenizer, prompt, system_prompt):
    """The evaluator's render_prompt: chat template with a generation prompt and thinking on."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=True)
        return text, tokenizer.encode(text, add_special_tokens=False)
    text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    return text, tokenizer.encode(text, add_special_tokens=True)


END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def normalize_output(prompt_text, output):
    """The trace as a continuation of the rendered prompt: no second <think> when the prompt opened one; an opening
    tag added when the prompt did not open one but the trace closes one. A trailing end-of-turn token (kept when the
    trace was decoded with special tokens) is removed: the trainer appends the EOS itself."""
    stripped_end = output.rstrip()
    while any(stripped_end.endswith(t) for t in END_TOKENS):
        for t in END_TOKENS:
            if stripped_end.endswith(t):
                stripped_end = stripped_end[: -len(t)].rstrip()
    if stripped_end != output.rstrip():
        output = stripped_end
    opens = prompt_text.rstrip().endswith("<think>")
    stripped = output.lstrip()
    if opens and stripped.startswith("<think>"):
        return stripped[len("<think>"):].lstrip("\n")
    if not opens and "</think>" in output and "<think>" not in output:
        # The model writes the opening tag itself (MiMo/Qwen3.5 templates render '<think>' + reasoning, no newline).
        return "<think>" + output
    return output


# ---------------------------------------------------------------- grading

class Grader:
    """Grades a completion against a row's extra data with the task's own reward functions (the evaluator's rule),
    falling back to normalised equality of the last \\boxed{} when they cannot run here (e.g. no math_verify)."""

    def __init__(self, reward_functions: Optional[list], log: Callable[[str], None] = print,
                 budget_seconds: Optional[float] = None):
        self.funcs: list = []
        self.log = log
        self.deadline = time.time() + float(_cfg("GRADE_SECONDS") if budget_seconds is None else budget_seconds)
        self.over_budget_logged = False
        for rf in reward_functions or []:
            src = rf.get("reward_func") if isinstance(rf, dict) else None
            weight = float(rf.get("reward_weight", 1.0)) if isinstance(rf, dict) else 1.0
            if not src or weight <= 0:
                continue
            try:
                ns: dict = {}
                exec(src, ns)  # noqa: S102 - the task's own reward source, as train_grpo.py runs it
                fn = next(v for k, v in ns.items() if callable(v) and not k.startswith("__"))
                self.funcs.append((fn, weight))
            except Exception as exc:  # pragma: no cover - logged and skipped
                log(f"[sn56][affine] reward function not loadable here: {type(exc).__name__}: {exc}")
        self.total_weight = sum(w for _, w in self.funcs) or 1.0
        self.native_ok = bool(self.funcs) and self._self_test()

    def _self_test(self) -> bool:
        try:
            got = self._native(["so \\boxed{4}", "so \\boxed{5}"], [{"answer": "4"}, {"answer": "4"}])
            ok = got is not None and got[0] > got[1]
        except Exception as exc:
            self.log(f"[sn56][affine] reward self-test failed ({type(exc).__name__}: {exc}); boxed-equality fallback")
            ok = False
        if not ok:
            self.log("[sn56][affine] task reward functions unusable here; boxed-equality fallback")
        return ok

    def _native(self, completions: list, extras: list) -> Optional[list]:
        total = [0.0] * len(completions)
        for fn, w in self.funcs:
            try:
                scores = fn(completions, extra_data=extras)
            except TypeError:
                scores = fn(completions)
            for i, s in enumerate(list(scores)[: len(completions)]):
                total[i] += w * max(0.0, min(1.0, float(s or 0.0)))
        return [t / self.total_weight for t in total]

    @staticmethod
    def fallback(completion: str, answer: Optional[str]) -> float:
        if answer is None:
            return 0.0
        boxed = last_boxed(final_answer_text(completion))
        if boxed is None:
            return 0.0
        return 1.0 if _norm_answer(boxed) == _norm_answer(answer) else 0.0

    def grade(self, completions: list, answer: Optional[str]) -> list:
        if not completions:
            return []
        if answer is None:
            return [0.0] * len(completions)
        if self.native_ok and time.time() > self.deadline and not self.over_budget_logged:
            self.over_budget_logged = True
            self.log("[sn56][affine] grading budget spent; boxed-equality for the remaining rows")
        if self.native_ok and time.time() <= self.deadline:
            try:
                got = self._native(completions, [{"answer": answer}] * len(completions))
                if got is not None:
                    return got
            except Exception:
                pass
        return [self.fallback(c, answer) for c in completions]


_WORKER_GRADER = None


def _init_grade_worker(reward_functions):
    global _WORKER_GRADER
    import quiet_mode  # noqa: F401
    _WORKER_GRADER = Grader(reward_functions, log=lambda _m: None, budget_seconds=1e12)


def _grade_chunk(chunk):
    return [_WORKER_GRADER.grade([text], answer)[0] for text, answer in chunk]


def grade_processes() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        cpus = os.cpu_count() or 1
    return max(1, min(int(_cfg("GRADE_PROCESSES")), cpus))


class GradePool:
    """Grades (text, answer) pairs with the task reward in worker processes (math-verify's timeouts use signals, which
    work in a worker's main thread), within GRADE_SECONDS; what is left after that is graded by boxed equality. Create it
    before the train file is loaded, so the forked workers do not share a copy of it."""

    def __init__(self, grader: "Grader", reward_functions, processes: int = None, log: Callable[[str], None] = print):
        self.grader, self.log, self.pool = grader, log, None
        self.processes = processes or grade_processes()
        if grader.native_ok and self.processes > 1:
            import multiprocessing as mp
            try:
                self.pool = mp.get_context("fork").Pool(self.processes, initializer=_init_grade_worker,
                                                        initargs=(reward_functions,))
            except Exception as exc:  # pragma: no cover - no fork here: grade in this process
                log(f"[sn56][affine] grading pool unavailable ({type(exc).__name__}: {exc}); grading in-process")

    def grade(self, pairs: list) -> list:
        if not pairs:
            return []
        if self.pool is None:
            return [self.grader.grade([t], a)[0] for t, a in pairs]
        size = 8
        chunks = [pairs[i:i + size] for i in range(0, len(pairs), size)]
        results = [None] * len(chunks)
        pending = {i: self.pool.apply_async(_grade_chunk, (c,)) for i, c in enumerate(chunks)}
        while pending and time.time() < self.grader.deadline:
            for i in [i for i, r in pending.items() if r.ready()]:
                try:
                    results[i] = pending.pop(i).get()
                except Exception:
                    results[i] = [Grader.fallback(t, a) for t, a in chunks[i]]
            if pending:
                time.sleep(0.05)
        if pending:
            self.log(f"[sn56][affine] grading budget spent with {len(pending)} of {len(chunks)} chunks left: "
                     f"boxed equality for those")
            for i in list(pending):
                results[i] = [Grader.fallback(t, a) for t, a in chunks[i]]
            self.close(terminate=True)
        return [x for chunk in results for x in chunk]

    def close(self, terminate: bool = False):
        if self.pool is not None:
            (self.pool.terminate if terminate else self.pool.close)()
            self.pool.join()
            self.pool = None


# ---------------------------------------------------------------- selection

@dataclass
class Trace:
    text: str
    source: str          # "rollout" or "sft"
    correct: bool
    chars: int
    closes_think: bool
    single_box: bool


@dataclass
class PromptGroup:
    index: int
    prompt: str
    answer: Optional[str]
    traces: list = field(default_factory=list)
    n_rollouts: int = 0
    n_rollouts_correct: int = 0

    @property
    def pass_rate(self) -> Optional[float]:
        return (self.n_rollouts_correct / self.n_rollouts) if self.n_rollouts else None

    @property
    def category(self) -> str:
        pr = self.pass_rate
        if pr is None:
            return "unknown"  # no rollouts: only reference traces, the model's pass rate is not known
        if pr == 0.0:
            return "unsolved"
        if pr >= 1.0:
            return "solved"
        return "mixed"


def _trace_key(t: Trace):
    # Closed reasoning first, one final box next, then shortest: a capped or boxless sample scores 0.
    return (not t.closes_think, not t.single_box, t.chars)


def build_groups(rows: list, dataset_type: dict, grader: Grader, log: Callable[[str], None] = print,
                 pool: Optional[GradePool] = None) -> list:
    prompt_col = dataset_type.get("field_prompt") or "prompt"
    extra_col = dataset_type.get("extra_column")
    roll_col = dataset_type.get("field_rollouts")
    sft_col = dataset_type.get("field_sft")
    groups = []
    stats = {"rows": 0, "no_prompt": 0, "no_answer": 0, "rollouts": 0, "rollouts_correct": 0, "rollouts_graded": 0,
             "sft": 0, "sft_correct": 0, "audited": 0, "audit_disagree": 0}
    pool = pool or GradePool(grader, None, processes=1, log=log)
    pending = []  # (group, source, text, given) in order; graded together below
    for i, row in enumerate(rows):
        stats["rows"] += 1
        prompt = row.get(prompt_col) if prompt_col in row else row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            stats["no_prompt"] += 1
            continue
        answer = row_answer(row, extra_col)
        if answer is None:
            stats["no_answer"] += 1
        g = PromptGroup(index=i, prompt=prompt, answer=answer)
        roll_items = _as_list(row.get(roll_col)) if roll_col else []
        sft_items = _as_list(row.get(sft_col)) if sft_col else []
        roll_texts = [(_trace_text(it), _trace_reward(it)) for it in roll_items]
        roll_texts = [(t, r) for t, r in roll_texts if isinstance(t, str) and t.strip()]
        sft_texts = [t for t in (_trace_text(it) for it in sft_items) if isinstance(t, str) and t.strip()]
        for text, given in roll_texts:
            pending.append((g, "rollout", text, given))
        for text in sft_texts:
            pending.append((g, "sft", text, None))
        groups.append(g)

    # The build's reward is the task's reward (Affine's math-verify grade): kept as it is. Only what has none is graded.
    to_grade = [k for k, (g, _src, _t, given) in enumerate(pending) if given is None and g.answer is not None]
    rng = random.Random(_cfg("SEED"))
    with_given = [k for k, (g, _s, _t, given) in enumerate(pending) if given is not None and g.answer is not None]
    audit = rng.sample(with_given, min(len(with_given), int(_cfg("AUDIT_ROLLOUTS"))))
    order = to_grade + audit
    audit_set = set(audit)
    scores = pool.grade([(pending[k][2], pending[k][0].answer) for k in order])
    graded = dict(zip(order, scores))
    for k in audit:
        stats["audited"] += 1
        stats["audit_disagree"] += int((graded[k] >= 0.5) != (pending[k][3] >= 0.5))
    for k, (g, source, text, given) in enumerate(pending):
        if given is not None:
            correct = given >= 0.5
        else:
            correct = k in graded and k not in audit_set and graded[k] >= 0.5
        if source == "rollout":
            g.n_rollouts += 1
            g.n_rollouts_correct += int(correct)
            stats["rollouts"] += 1
            stats["rollouts_correct"] += int(correct)
            stats["rollouts_graded"] += int(given is None)
        else:
            stats["sft"] += 1
            stats["sft_correct"] += int(correct)
        g.traces.append(_make_trace(text, source, correct))
    log(f"[sn56][affine] rows: {json.dumps(stats)}")
    return groups


def _make_trace(text: str, source: str, correct: bool) -> Trace:
    answer_part = final_answer_text(text)
    return Trace(text=text, source=source, correct=bool(correct), chars=len(text),
                 closes_think=THINK_CLOSE in text, single_box=count_boxed(answer_part) == 1)


def pick_traces(g: PromptGroup, max_chars: int) -> list:
    # Only finished traces: a rollout or trace can be cut off (longer than its sampling cap or the context window), and
    # one whose reasoning never closes teaches the model not to stop, which the evaluator's 32k cap scores 0.
    usable = sorted([t for t in g.traces if t.correct and t.closes_think and t.chars <= max_chars], key=_trace_key)
    cat = g.category
    k = {"mixed": _cfg("PER_MIXED"), "unsolved": _cfg("PER_UNSOLVED"), "solved": _cfg("PER_SOLVED"),
         "unknown": _cfg("PER_UNKNOWN")}[cat]
    if cat == "unsolved":
        # No rollout solved it: only verified reference traces can teach it.
        usable = [t for t in usable if t.source == "sft"] or usable
    return usable[: max(0, int(k))]


def split_and_select(groups: list, log: Callable[[str], None] = print) -> tuple:
    """(train examples, dev examples, dev prompts). An example is {"prompt", "output", "answer", "category"}."""
    rng = random.Random(_cfg("SEED"))
    max_chars = _cfg("MAX_OUTPUT_CHARS")
    with_answer = [g for g in groups if g.answer is not None and any(t.correct for t in g.traces)]
    mixed = [g for g in with_answer if g.category == "mixed"]
    others = [g for g in with_answer if g.category != "mixed"]
    rng.shuffle(mixed)
    rng.shuffle(others)
    n_dev = min(_cfg("DEV_PROMPTS"), max(0, len(with_answer) // 10))
    # Dev prompts are mostly mixed ones: the prompts where a change in the model shows.
    n_dev_mixed = min(len(mixed), (n_dev * 3) // 4)
    dev_groups = mixed[:n_dev_mixed] + others[: n_dev - n_dev_mixed]
    dev_ids = {g.index for g in dev_groups}
    dev_prompts_text = {g.prompt for g in dev_groups}

    train, by_cat = [], {"mixed": [], "unsolved": [], "solved": [], "unknown": []}
    for g in groups:
        if g.index in dev_ids or g.prompt in dev_prompts_text or g.answer is None:
            continue
        for t in pick_traces(g, max_chars):
            by_cat[g.category].append({"prompt": g.prompt, "output": t.text, "answer": g.answer,
                                       "category": g.category, "source": t.source})
    core = by_cat["mixed"] + by_cat["unsolved"]
    solved = by_cat["solved"] + by_cat["unknown"]  # capped together: neither is a prompt the model is known to fail
    share = float(_cfg("SOLVED_SHARE"))
    if core and share < 1.0:
        cap = int(len(core) * share / max(1e-6, 1.0 - share))
        if len(solved) > cap:
            rng.shuffle(solved)
            solved = solved[:cap]
    train = core + solved
    rng.shuffle(train)
    train = train[: _cfg("MAX_TRAIN_EXAMPLES")]

    dev = []
    for g in dev_groups:
        for t in pick_traces(g, max_chars)[:1]:
            dev.append({"prompt": g.prompt, "output": t.text, "answer": g.answer, "category": g.category,
                        "source": t.source})
    dev_prompts = [{"prompt": g.prompt, "answer": g.answer, "category": g.category,
                    "pass_rate": g.pass_rate} for g in dev_groups]
    no_closed = sum(1 for g in groups for t in g.traces if t.correct and not t.closes_think)
    too_long = sum(1 for g in groups for t in g.traces if t.correct and t.closes_think and t.chars > max_chars)
    log(f"[sn56][affine] select: train={len(train)} (mixed={len(by_cat['mixed'])}, unsolved={len(by_cat['unsolved'])}, "
        f"solved+unknown={len(solved)}/{len(by_cat['solved']) + len(by_cat['unknown'])}), dev={len(dev)} examples over "
        f"{len(dev_groups)} prompts; correct traces left out: {no_closed} unclosed reasoning, {too_long} over {max_chars} chars")
    return train, dev, dev_prompts


def load_rows(path: str) -> list:
    with open(path) as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(stripped)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def prepare(request_path: str) -> dict:
    """Prep step (run as `python affine_data.py <request>`): writes the train/dev/guard files the request names."""
    with open(request_path) as f:
        info = json.load(f)
    req = info["train_request"]
    dataset_type = req["dataset_type"]
    grader = Grader(dataset_type.get("reward_functions"))
    pool = GradePool(grader, dataset_type.get("reward_functions"))  # forked before the train file is in memory
    try:
        rows = load_rows(req["dataset"])
        groups = build_groups(rows, dataset_type, grader, pool=pool)
    finally:
        pool.close()
    del rows
    train, dev, dev_prompts = split_and_select(groups)
    if not train:
        raise SystemExit("[sn56][affine] no usable training traces")
    for key, data in (("affine_train_path", train), ("affine_dev_path", dev), ("affine_guard_path", dev_prompts)):
        os.makedirs(os.path.dirname(req[key]) or ".", exist_ok=True)
        with open(req[key], "w") as f:
            json.dump(data, f, ensure_ascii=False)
    summary = {"train": len(train), "dev": len(dev), "guard_prompts": len(dev_prompts),
               "grader": "task" if grader.native_ok else "boxed-equality"}
    print(f"[sn56][affine] prep done: {json.dumps(summary)}", flush=True)
    return summary


if __name__ == "__main__":
    import sys

    import quiet_mode  # noqa: F401

    prepare(sys.argv[1])
