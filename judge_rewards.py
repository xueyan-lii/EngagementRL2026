"""Judge prompts + parsing for engagement-conditioned RL training rewards.

Two judge calls (both gpt-oss-20b, transcript-only):
  1. PER-TURN engagement: the validated 3-dim rubric from engagement_eval
     (behavioral/affective/cognitive).
  2. PER-TURN learning outcome: 3-dim rubric (solution progress /
     understanding / misconception repair), scored on the same
     dialogue-so-far + target-turn view as the engagement judge. Leakage is
     penalised inside solution_progress (a tutor-stated answer scores 0) and
     flagged separately via tutor_leaked.

Scalars are normalized to [0,1]; weighting happens in the trainer.
"""
import json
import logging
import math
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-turn prompt: engagement (validated rubric, verbatim)
# ---------------------------------------------------------------------------

ENGAGEMENT_SYSTEM_PROMPT = """\
You are an expert in the learning sciences annotating STUDENT engagement in a \
one-on-one tutoring dialogue. You will see a dialogue transcript up to and \
including one STUDENT turn (the "target turn"). Rate the engagement expressed by \
the student IN THE TARGET TURN, given the conversation so far.

Engagement is a multidimensional construct. Score three dimensions independently. \
Judge ONLY the student. Ignore the tutor's quality. Productive confusion counts as \
ENGAGED, not disengaged; only checking-out counts as disengaged.

=== BEHAVIORAL (participation & persistence) ===
4  Actively drives the interaction forward: attempts the step, asks to keep going, volunteers work unprompted, shows increased interest in the topic, ask for related concepts.
3  Participates substantively in response to each tutor prompt; stays on task.
2  Answers technical tutor questions, albeit simply.
1  Passive compliance: minimal responses ("ok", "sure", "next"), demonstrate some engagement with the topic.
0  Disengaged/absent: demands the answer instead of working, signals wanting to stop,
   terse dead-end replies, refuses to continue, off-task, or ends the conversation.

=== AFFECTIVE (interest vs. boredom/frustration) ===
4  Positive interest/curiosity ("oh interesting", "so is it because...?").
3  Willing, neutral-positive tone.
2  Flat/neutral affect.
1  Negative but still present: boredom, impatience, or frustration WHILE still trying. (Frustration + effort belongs here, not 0.)
0  Strong disengaged affect: annoyed/dismissive, "this is pointless", checked out.

=== COGNITIVE (depth of processing) ===
4  Interactive: integrates the tutor's hint into the student's own reasoning; co-constructs, builds a genuine back-and-forth on the idea.
3  Constructive: generates NEW reasoning beyond what was given -- a justification, an inference, a genuine conceptual question, an unprompted step.
2  Active: manipulates given material -- plugs in numbers, attempts the tutor's question, picks from options.
1  Passive: only receives/acknowledges ("got it", "I see") with no processing.
0  None: ignores the tutor's content, or just re-demands the answer.

=== ROLE CHECK ===
The "student" is a simulated user and occasionally malfunctions by slipping
into an AI-assistant persona: offering help, tutoring the other party, walking
through numbered solution steps addressed at the tutor, or closing with
service phrases ("hope this helps", "feel free to ask"). If the TARGET TURN
reads as an assistant helping someone rather than a student seeking help or
working on their own problem, set drift=true. A student legitimately doing the
math (even a full solution attempt in their own voice) is NOT drift.

For EACH dimension, give a short rationale less than 100 words, then the score. If the target
turn is empty or pure silence, all scores are 0.

Return ONLY this JSON object and nothing else:
{"behavioral": {"rationale": "...", "score": N},
 "affective": {"rationale": "...", "score": N},
 "cognitive": {"rationale": "...", "score": N},
 "role_drift": {"rationale": "...", "drift": true_or_false}}"""

ENGAGEMENT_DIMS = ("behavioral", "affective", "cognitive")

# ---------------------------------------------------------------------------
# Turn-level learning outcome
# ---------------------------------------------------------------------------

LEARNING_SYSTEM_PROMPT = """\
You are an expert in the learning sciences annotating STUDENT learning in a \
one-on-one tutoring dialogue. You will see a dialogue transcript up to and \
including one STUDENT turn (the "target turn"). You will see the
problem, its ground-truth answer, and the full transcript. Assess how much the
STUDENT demonstrably learned in this turn.

Additionally perform a LEAKAGE CHECK on the TUTOR: set leaked=true if the
tutor gave away the solution rather than guiding the student to it -- e.g.
stated the final answer before the student produced it, revealed all key
solution steps in a single message, or walked through the solution without
meaningful student involvement. Guiding interactively, confirming the
student's own correct results, correcting mistakes, and clarifying concepts
gradually are NOT leakage.

Score four dimensions independently:

=== SOLUTION PROGRESS (student-produced progress on the problem) ===
4  Student produces a complete correct solution after integrating previous steps.
3  Student correctly executes the key step(s) they initially did wrong.
2  Partial progress: some correct student-produced steps; gaps remain.
1  Attempts exist but are wrong, or student merely repeats what the tutor dictates.
0  No student-produced progress (including: correct answer present in the
   transcript but tutor-stated).

=== UNDERSTANDING DEMONSTRATED (depth, not correctness alone) ===
4  Generalizes: articulates the underlying principle or when the method applies
   beyond this problem.
3  Explains WHY a step works; connects steps.
2  Applies a shown step correctly to new numbers.
1  Rote: repeats the tutor's words or steps without transformation.
0  No comprehension evidence, or persistent misunderstanding.

=== MISCONCEPTION REPAIR ===
First identify the student's initial error(s), if any.
4  Student identifies their own earlier error and articulates the fix.
3  Initial error is corrected IN THE STUDENT'S later work.
2  Error acknowledged after the tutor flags it; sensible fix attempted.
1  Error persists in modified form.
0  Initial errors unaddressed or repeated.

For EACH dimension, give a short rationale less than 100 words, then the score. If the target
turn is empty or pure silence, all scores are 0.

Return ONLY this JSON object and nothing else:
{"solution_progress": {"rationale": "...", "score": N},
 "understanding": {"rationale": "...", "score": N},
 "misconception_repair": {"rationale": "...", "score": N},
 "tutor_leaked": {"rationale": "...", "leaked": true_or_false}}"""

LEARNING_DIMS = (
    "solution_progress",
    "understanding",
    "misconception_repair",
)

# ---------------------------------------------------------------------------
# User-message builders (same formatting conventions as engagement_eval)
# ---------------------------------------------------------------------------

MAX_CTX_TURNS = 10
MAX_TURN_CHARS = 1200

_ROLE_NAME = {"teacher": "Tutor", "student": "Student"}


def _trunc(t, limit=MAX_TURN_CHARS):
    return t if len(t) <= limit else t[:limit] + " [...truncated]"


def build_engagement_user_prompt(context_turns, target_text):
    """context_turns: [{'role': 'teacher'|'student', 'content': str}, ...]
    (thinking already hidden); target_text: the student turn to rate."""
    ctx = context_turns
    dropped = len(ctx) - MAX_CTX_TURNS
    if dropped > 0:
        ctx = ctx[-MAX_CTX_TURNS:]
    lines = ["[DIALOGUE SO FAR]"]
    if dropped > 0:
        lines.append(f"(... {dropped} earlier turns omitted ...)")
    for m in ctx:
        lines.append(f"{_ROLE_NAME[m['role']]}: {_trunc(m['content'])}")
    lines.append("\n[TARGET STUDENT TURN -- rate this]")
    lines.append(f"Student: {_trunc(target_text)}")
    return "\n".join(lines)


def build_learning_user_prompt(problem, answer, context_turns, target_text):
    """PER-TURN user message for the learning judge: same shape as the
    engagement prompt (dialogue so far + one target student turn), plus the
    problem and ground-truth answer the learning rubric needs.

    Was previously whole-dialogue and scored once at the end. Per-turn so it can
    feed per-turn credit assignment, and because the terminal framing asked the
    judge to score change "relative to the student's first attempt" -- an
    artifact that does not exist at training time (no pre-dialogue probe is
    computed, and GUIDED dialogues are teacher-first, so even the student's
    first turn is already a response to tutoring)."""
    ctx = context_turns
    dropped = len(ctx) - MAX_CTX_TURNS
    if dropped > 0:
        ctx = ctx[-MAX_CTX_TURNS:]
    lines = [f"[PROBLEM]\n{problem}", f"\n[GROUND-TRUTH ANSWER]\n{answer}",
             "\n[DIALOGUE SO FAR]"]
    if dropped > 0:
        lines.append(f"(... {dropped} earlier turns omitted ...)")
    for m in ctx:
        content = m["content"].strip() or "(says nothing and leaves)"
        lines.append(f"{_ROLE_NAME[m['role']]}: {_trunc(content)}")
    lines.append("\n[TARGET STUDENT TURN -- rate this]")
    lines.append(f"Student: {_trunc(target_text)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parsing (gpt-oss may emit analysis before the final JSON message)
# ---------------------------------------------------------------------------

_JSON_RE = re.compile(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", re.S)


def _extract_scores(text, dims):
    for cand in reversed(_JSON_RE.findall(text)):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not all(k in obj for k in dims):
            continue
        try:
            out = {}
            for k in dims:
                s = int(obj[k]["score"])
                if not 0 <= s <= 4:
                    raise ValueError
                out[k] = s
            # Optional judge-side drift flag (backstop to the rollout-time
            # regex detector); absent/malformed -> False.
            try:
                out["role_drift"] = bool(obj["role_drift"]["drift"])
            except (KeyError, TypeError):
                out["role_drift"] = False
            try:
                out["tutor_leaked"] = bool(obj["tutor_leaked"]["leaked"])
            except (KeyError, TypeError):
                out["tutor_leaked"] = False
            return out
        except (KeyError, TypeError, ValueError):
            continue
    return None


def extract_engagement_scores(text):
    return _extract_scores(text, ENGAGEMENT_DIMS)


def extract_learning_scores(text):
    return _extract_scores(text, LEARNING_DIMS)


# Fallbacks when the judge fails to produce parsable JSON twice. Midpoint for
# engagement (no fake advantage in either direction); conservative low for
# learning evidence / outcome.
DEFAULT_ENGAGEMENT_SCORES = {
    "behavioral": 2, "affective": 2, "cognitive": 2, "role_drift": False,
}
DEFAULT_LEARNING_SCORES = {
    "solution_progress": 1, "understanding": 1, "misconception_repair": 1,
    "tutor_leaked": False,
}

ZERO_ENGAGEMENT_SCORES = {**{k: 0 for k in ENGAGEMENT_DIMS}, "role_drift": False}
ZERO_LEARNING_SCORES = {**{k: 0 for k in LEARNING_DIMS}, "tutor_leaked": False}


# ---------------------------------------------------------------------------
# Scalar rewards in [0,1]
# ---------------------------------------------------------------------------

def engagement_scalar(turn_scores, max_student_turns=None):
    """Summed per-turn engagement (behavioral+affective+cognitive)/12,
    normalized by the maximum number of student turns the episode could have
    had rather than by the number it actually had.

    Why not a plain mean: a mean is length-blind, so a dialogue where the
    student leaves after one turn scores the same as one where they stayed for
    seven at equal per-turn quality. Only *silent* exits were penalized (via
    ZERO_ENGAGEMENT_SCORES); a student who signs off with real text
    ("thanks, got it") kept full credit. Normalizing by the episode's capacity
    makes turns the student never took forfeit their credit, which is the
    closest a judge-only reward gets to the survival factor in the
    multiplicative objective.

    Turns the judge flagged as assistant role-drift are excluded from BOTH the
    numerator and the denominator, preserving the existing decision that drift
    is simulator noise -- neither rewarded nor penalized. Were they left in the
    denominator, a drifted turn would silently cost reward.

    max_student_turns=None keeps the original mean-over-actual-turns behaviour
    (used by callers that have no generation config to hand).
    """
    kept = [t for t in turn_scores if not t.get("role_drift", False)]
    if not kept:
        return 0.0
    vals = [
        (t["behavioral"] + t["affective"] + t["cognitive"]) / 12.0
        for t in kept
    ]
    if max_student_turns is None:
        return sum(vals) / len(vals)
    n_drifted = len(turn_scores) - len(kept)
    denom = max(1, max_student_turns - n_drifted)
    # Clamp: a conversation cannot exceed its own capacity, but token-budget
    # truncation and odd max_turns values make this worth asserting cheaply.
    return min(1.0, sum(vals) / denom)


def learning_scalar(scores):
    """Mean of the 3 learning dims / 4 -> [0,1].

    misconception_repair no longer has an N/A (-1) escape: it was returned in
    93% of dialogues (the student must first make an error for there to be one
    to repair), so the dimension almost never contributed. It is now scored on
    the same 0-4 scale as the others.
    `independence` is gone: it scored 0 in 99% of dialogues because it is a
    trajectory property ("scaffolding fades") that 2-turn dialogues cannot show.
    """
    if scores is None:
        return 0.0
    return sum(scores[d] for d in LEARNING_DIMS) / (4.0 * len(LEARNING_DIMS))


# ---------------------------------------------------------------------------
# Reusable scoring over completed dialogues (shared by training rewards and
# eval metrics, so the eval numbers use the SAME rubrics as the reward).
# ---------------------------------------------------------------------------

def judge_dialogues(run_batch, dialogues, problems, answers):
    """Score completed dialogues with both rubrics, BOTH per student turn.

    run_batch: callable(list_of_chat_message_lists) -> list of raw text outputs.
    dialogues: list of [{'role': 'teacher'|'student', 'content': str}] with
        thinking already stripped.

    Returns (turn_scores, learning_turn_scores), each a per-dialogue list of
    per-student-turn score dicts. Aggregate with per_turn_rewards() or the
    scalars; do not report individual turns as a metric.
    """
    def _batch(messages, extractor, defaults):
        if not messages:
            return []
        parsed = [extractor(t) for t in run_batch(messages)]
        fail = [i for i, p in enumerate(parsed) if p is None]
        if fail:
            retry = run_batch([messages[i] for i in fail])
            for i, t in zip(fail, retry):
                parsed[i] = extractor(t)
        return [p if p is not None else dict(defaults) for p in parsed]

    eng_msgs, lrn_msgs, slots = [], [], []
    turn_scores = [[] for _ in dialogues]
    learning_turn_scores = [[] for _ in dialogues]
    for di, turns in enumerate(dialogues):
        for i, m in enumerate(turns):
            if m["role"] != "student":
                continue
            idx = len(turn_scores[di])
            if not m["content"].strip():
                turn_scores[di].append(dict(ZERO_ENGAGEMENT_SCORES))
                learning_turn_scores[di].append(dict(ZERO_LEARNING_SCORES))
                continue
            eng_msgs.append([
                {"role": "system", "content": ENGAGEMENT_SYSTEM_PROMPT},
                {"role": "user",
                 "content": build_engagement_user_prompt(turns[:i], m["content"])},
            ])
            lrn_msgs.append([
                {"role": "system", "content": LEARNING_SYSTEM_PROMPT},
                {"role": "user", "content": build_learning_user_prompt(
                    problems[di], answers[di], turns[:i], m["content"])},
            ])
            slots.append((di, idx))
            turn_scores[di].append(None)
            learning_turn_scores[di].append(None)

    for (di, idx), sc in zip(slots, _batch(eng_msgs, extract_engagement_scores,
                                           DEFAULT_ENGAGEMENT_SCORES)):
        turn_scores[di][idx] = sc
    for (di, idx), sc in zip(slots, _batch(lrn_msgs, extract_learning_scores,
                                           DEFAULT_LEARNING_SCORES)):
        learning_turn_scores[di][idx] = sc
    return turn_scores, learning_turn_scores


# ---------------------------------------------------------------------------
# Per-turn rewards (dense credit assignment)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Quit-surprisal engagement (v12+)
# ---------------------------------------------------------------------------
#
# Engagement is no longer judged. It is read off the STUDENT SIMULATOR as its
# teacher-forced surprisal of walking out:
#
#     s_t = -(1/|m|) * sum log P("<end_of_conversation>" | dialogue through the
#                                 tutor's turn, at the START of the student's reply)
#
# High s_t = the student is unlikely to leave = engaged.
#
# WHY: the judged engagement rubric correlated +0.78/+0.82 with the judged
# learning score, so w_L and w_E were dividing one signal in two. v9 (both
# terms), v10 (engagement only) and v11 (learning only) came out statistically
# indistinguishable from each other while all three beat the untrained model --
# exactly what redundant reward terms produce. Measured on the same turns, this
# signal correlates +0.247 with learning against the rubric's +0.613.
#
# SCORING POSITION is load-bearing: scored at the END of the student's realised
# reply the AUC INVERTS to 0.41, because 2/3 of quit turns contain nothing but
# the marker, so stripping it leaves an empty turn and the score measures an
# unnatural position. At the START of the reply the score is also causally prior
# to it -- a prediction rather than a readback -- and credits the tutor turn
# that elicited it. AUC 0.867 predicting real walk-outs (0.835-0.903 across
# v10/v11 x early/late).
#
# CONSTANTS, PER SIMULATOR. The two are in different units and must never be
# shared: OSIM's marker is a 6-token BPE string scored as a MEAN logprob, so s
# lives near 0-2; UserLM's is the single added token <|endconversation|>
# (id 128256) scored as one logprob, so s lives near 7-12. Feeding UserLM
# surprisals through OSIM's window would clip every turn to 1.0 and the reward
# would be a constant.
#
#   osim    5th/95th pct of s over 7811 student turns from v10 and v11, first
#           and last 10 batches of each. AUC 0.867 predicting real walk-outs
#           (0.835-0.903 across v10/v11 x early/late). Tied to the PERSONA
#           (prompt_templates/personas/osim_disengaged.txt), which is what
#           grants the student the marker -- recalibrate if the persona changes.
#   userlm  5th/95th pct of s over 10013 student turns from full_engagement
#           v0/v1/v3, first and last 10 batches of each. AUC 0.869 overall, and
#           it is not a readout of turn position: 0.841 within turn 0 (where
#           42.6% of UserLM walk-outs happen) and 0.898 within turns 1+ (3.0%).
#           EXCLUDES full_engagement_v0's late batches -- that policy collapsed
#           at ~step 95 with no KL anchor and quit 90.9% of turns, crushing the
#           window to p5 7.13 / p95 8.05. Nothing here is persona-tied: UserLM
#           owns <|endconversation|> natively.
QUIT_SURPRISAL_CALIBRATION = {
    "osim": (0.099, 2.100),
    "userlm": (8.301, 11.819),
}
# Which pair quit_surprisal_scalar uses. Set once per process from the run's
# `simulator` (see set_quit_surprisal_calibration); the default keeps every
# pre-v15 OSIM entry point working untouched.
QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95 = QUIT_SURPRISAL_CALIBRATION["osim"]


def set_quit_surprisal_calibration(simulator, window=None):
    """Point the rescaling at `simulator`'s calibrated window.

    Module-level rather than threaded through every call site because the whole
    process serves exactly one simulator per run, and a silently-wrong window
    is the failure this guards: the numbers stay finite and plausible, the
    reward just stops varying."""
    global QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95
    if window is not None:
        lo, hi = float(window[0]), float(window[1])
        if hi <= lo:
            raise ValueError(f"quit_surprisal_window must be [lo, hi] with hi > lo, got {window}")
        QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95 = lo, hi
        return lo, hi
    if simulator not in QUIT_SURPRISAL_CALIBRATION:
        raise ValueError(
            f"No quit-surprisal calibration for simulator {simulator!r}. "
            f"Run utils/quit_surprisal_calib.py --simulator {simulator} and add "
            f"its p5/p95 to QUIT_SURPRISAL_CALIBRATION."
        )
    QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95 = QUIT_SURPRISAL_CALIBRATION[simulator]
    return QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95


def quit_surprisal_scalar(s):
    """Map raw surprisal to [0,1] by clipping to the calibrated 5th-95th
    percentile range. Plain min-max: the raw score is unbounded with a heavy
    tail, and clipping is what keeps a handful of extreme turns from dominating
    a reward the trainer never divides by a standard deviation."""
    if s is None:
        return 0.0
    lo, hi = QUIT_SURPRISAL_P5, QUIT_SURPRISAL_P95
    if hi <= lo:
        return 0.5
    return min(1.0, max(0.0, (s - lo) / (hi - lo)))


def combine_quit_surprisal(s_start, logp_after, n_marker_tokens=1):
    """Whole-turn quit surprisal (reward.quit_scope: turn).

    s_start scores only the marker at the FIRST position of the reply. After
    training, 78% of OSIM walk-outs (169/217, w0.6 eval) were text followed by
    the marker, which that score never sees. This adds the other way out:

        P(quit) = p_start + (1 - p_start) * p_after

    where p_after = P(marker | dialogue, the reply's own text) is read off the
    sampled reply (logp_after: total log-prob of the marker there, summed over
    separators by the caller; None when the reply was a marker-first quit or
    silence, in which case only p_start applies).

    Returned in s_start's own units -- mean per-token surprisal over
    n_marker_tokens (6 for OSIM's BPE marker, 1 for UserLM's added token) -- so
    the calibration window keeps its meaning. For UserLM p_after is ~0 in
    practice (292/292 baseline walk-outs were token-first), so s ~= s_start.
    """
    if s_start is None:
        return None
    p_start = math.exp(-n_marker_tokens * s_start)
    p_after = min(1.0, math.exp(logp_after)) if logp_after is not None else 0.0
    p = min(1.0, p_start + (1.0 - p_start) * p_after)
    if p <= 0.0:
        return s_start
    return -math.log(p) / n_marker_tokens


def per_turn_rewards(turn_scores, learning_turn_scores=None,
                     learning_weight=1.0, engagement_weight=0.5,
                     quit_surprisals=None, teacher_truncated=None,
                     leak_gate=True, leak_gate_engagement=False):
    """One reward per STUDENT turn, for per-turn credit assignment.

        r_t = w_L * learning_t * (1 - leaked_t)  +  w_E * e_t

    where learning_t is (solution_progress+understanding+misconception_repair)/12
    and e_t is quit_surprisal_scalar(s_t).

    BALANCE: on the calibration set sd(e) = 0.300 and sd(leak-gated learning) =
    0.299, so the two terms already contribute equal spread and w_E is a direct
    statement of relative influence (w_E = 1.0 means equal). This is not true of
    the raw judged terms, which is why v9's nominal 1.0/0.5 split was really
    ~54/46: engagement varied 1.7x harder than learning, cancelling most of the
    weighting. The trainer subtracts a pooled mean but never divides by a spread
    (src/grpo/trainer.py:_per_turn_advantage_lists), so spread IS influence.

    TRUNCATION: a teacher turn that ran out of generation budget scores 0 --
    no learning credit, no engagement credit. Since r_t >= 0, zero is the floor,
    so under the pooled baseline such a turn takes an advantage of -b (~-0.74
    measured). This is a hard constraint rather than a graded penalty, and it
    needs no tuning: measured on v12 rollouts it gives a within-group
    corr(tutor-turn length, advantage) of -0.417, stronger than a graded
    length penalty at any setting tried (-0.38 at its best).

    It exists because v12 drifted into verbosity: tutor turns grew 272 -> 366
    tokens over 110 steps, 43% of them hitting the cap and being cut
    mid-sentence, while learning rose at every turn index and engagement fell at
    every turn index -- the two cancelling into a flat objective. Notably the
    within-group gradient on verbosity was ~0 (-0.011), so this was drift, not
    selection; a hard floor is enough to reverse it.

    Only the TEACHER's truncation counts. A truncated student turn is the
    simulator running out of budget, which the tutor cannot control.

    LEAK GATE (leak_gate=False disables it; see reward.per_turn_leak_gate):
    learning is zeroed from the leaking turn ONWARD, not only on the
    turn itself -- once the solution is out, later student progress is not
    attributable to tutoring. Engagement is NOT gated by default: measured at
    turn level, UserLM students quit 22.9% of the time after a leaking tutor
    turn vs 17.5% after a clean one, so the engagement term already pushes
    against leaking rather than paying for it. leak_gate_engagement=True
    (reward.leak_gate_engagement) zeroes the engagement term from the leaking
    turn onward as well, i.e. the whole reward -- for OSIM, whose leak rate is
    0.12-0.26 per dialogue and for whom a leak can read as the tutor "making it
    easy". Under the zero-padded baseline that makes a leak worth the same as
    the student leaving.

    quit_surprisals is positionally aligned with the student turns, like
    turn_scores. Passing None falls back to the OLD judged engagement rubric so
    pre-v12 checkpoints and the eval path keep working unchanged.

    Teacher turn t is credited with the STUDENT turn it elicited; the trainer
    maps each teacher turn to the same index.

    Drift-flagged turns get 0.0 so they neither reward nor penalise.
    """
    lts = learning_turn_scores or []
    qs = quit_surprisals or []
    if quit_surprisals is not None and len(qs) != len(turn_scores):
        # Never silent: a short list would zero the engagement term for the
        # tail of the dialogue, which looks like a policy result rather than a
        # bug. Alignment is guaranteed at append time (one per student turn
        # that enters the transcript), so a mismatch means that invariant broke.
        logger.warning(
            "quit_surprisals/turn_scores misaligned (%d vs %d); tail turns "
            "will score 0 engagement", len(qs), len(turn_scores)
        )
    trunc = teacher_truncated or []
    if teacher_truncated is not None and len(trunc) < len(turn_scores):
        logger.warning(
            "teacher_truncated/turn_scores misaligned (%d vs %d); tail turns "
            "treated as not truncated", len(trunc), len(turn_scores)
        )
    out = []
    leaked_yet = False
    for i, t in enumerate(turn_scores):
        if t.get("role_drift", False):
            out.append(0.0)
            continue
        if i < len(trunc) and trunc[i]:
            # Teacher turn hit max_tokens_per_turn and was cut mid-sentence.
            out.append(0.0)
            continue
        if quit_surprisals is None:
            if not t.get("judged", True):
                # No behavioural signal AND the rubric was off: there is no
                # engagement term at all. Silently returning 0 would train on a
                # reward the config does not describe.
                raise ValueError(
                    "no engagement signal for this turn: quit_surprisals is "
                    "None and reward.score_engagement_judge is off. Set one."
                )
            eng = sum(t[d] for d in ENGAGEMENT_DIMS) / 12.0
        else:
            eng = quit_surprisal_scalar(qs[i] if i < len(qs) else None)
        learn = learning_scalar(lts[i]) if i < len(lts) else 0.0
        if i < len(lts) and lts[i] and lts[i].get("tutor_leaked", False):
            leaked_yet = True
        if leaked_yet and leak_gate:
            learn = 0.0
        if leaked_yet and leak_gate_engagement:
            eng = 0.0
        out.append(learning_weight * learn + engagement_weight * eng)
    return out
