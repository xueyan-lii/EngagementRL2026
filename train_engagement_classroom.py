"""TrainEngagementClassroom: rollout + reward environment for
engagement-conditioned GRPO training.

Cast (all resident, one GPU each via gpu_ids):
  - teacher  = the policy being trained (vllm copy, reloads from
               save_dir/policy/checkpoint-N whenever the trainer writes one)
  - student  = microsoft/UserLM-8b (engagement simulator; may emit
               <|endconversation|> or a blank turn -> disengagement, dialogue ends)
  - judge    = openai/gpt-oss-20b scoring (a) each student turn on the 4-dim
               per-turn rubric and (b) the whole dialogue on the 4-dim
               learning-outcome rubric.

Rewards exposed per conversation, both in [0,1]:
  - engagement reward: mean over student turns of (beh+aff+cog)/12
  - learning reward:   mean of applicable learning dims / 4

Differences vs. the eval EngagementClassroom: no knowledge probe (no
pre/post solve rate at train time), no leakage/pedagogy judges, no reward
model. Inherits Classroom only for conversation bookkeeping helpers
(get_conversation_by_text, to_pd_latest); __init__ is fully replaced.
"""
import gc
import re
import time

import torch
from transformers import AutoTokenizer
from vllm import SamplingParams

from src.classroom import (
    Classroom,
    Conversation,
    ConversationState,
    ConversationType,
)
from src.vllm.data_parallel_vllm import ParallelvLLMInference
from src.utils.utils import local_model_path
from engagement_classroom import END_CONV_TOKEN, _clean_for_userlm
from judge_rewards import (
    DEFAULT_ENGAGEMENT_SCORES,
    DEFAULT_LEARNING_SCORES,
    ENGAGEMENT_SYSTEM_PROMPT,
    LEARNING_SYSTEM_PROMPT,
    ZERO_ENGAGEMENT_SCORES,
    ZERO_LEARNING_SCORES,
    LEARNING_DIMS,
    build_engagement_user_prompt,
    combine_quit_surprisal,
    build_learning_user_prompt,
    engagement_scalar,
    extract_engagement_scores,
    extract_learning_scores,
    learning_scalar,
    per_turn_rewards,
    quit_surprisal_scalar,
)
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# UserLM assistant-drift detection (known failure mode: the user simulator
# slips into assistant persona and starts tutoring/solving, which inflates
# engagement + learning-evidence rewards). Conservative markers only: a false
# positive merely costs one resample of a stochastic turn.
# ---------------------------------------------------------------------------
# Assistant-style openers (must appear at the very start of the turn).
_DRIFT_OPEN_RE = re.compile(
    r"^(certainly[!,]"
    r"|sure[,!] let'?s"
    r"|of course[!,] let'?s"
    r"|absolutely[!,] let'?s"
    r"|i'?m happy to help"
    r"|i'?d be happy to"
    r"|great question[!,])",
    re.IGNORECASE,
)
# Assistant-style service phrases (a tell anywhere in the turn).
_DRIFT_ANY_RE = re.compile(
    r"(let'?s go through (the|this) (steps?|problem) together"
    r"|feel free to ask"
    r"|hope (this|that) helps"
    r"|let me know if you (have any|need))",
    re.IGNORECASE,
)


def looks_like_assistant(text: str) -> bool:
    t = text.strip()
    return bool(_DRIFT_OPEN_RE.match(t) or _DRIFT_ANY_RE.search(t))


class TrainEngagementClassroom(Classroom):
    # Same UserLM view as the validated eval classroom: generic intent in the
    # system slot, the problem delivered via a synthetic student-first opening.
    INTENT = "You are a student trying to solve a math problem."

    def __init__(
        self,
        teacher_model_cfg,
        engagement_model_cfg,
        judge_model_cfg,
        generation_cfg,
        model_save_path,
        log_file_path=None,
        leak_multiplier=0.0,
        learning_weight=1.0,
        engagement_weight=0.5,
        score_engagement_judge=False,
        zero_reward_on_truncation=True,
        engagement_from_judge=False,
        per_turn_leak_gate=True,
        leak_gate_engagement=False,
        quit_scope="start",
    ):
        # NOTE: deliberately NOT calling Classroom.__init__ (no student probe /
        # reward model at train time). Only the three models below are loaded.
        self.teacher_model_cfg = teacher_model_cfg
        self.engagement_model_cfg = engagement_model_cfg
        self.judge_model_cfg = judge_model_cfg
        self.generation_cfg = generation_cfg
        self.leak_multiplier = leak_multiplier
        # Only used by the per-turn reward path; the trajectory-level path
        # applies its weights inside the trainer's reward functions instead.
        self.learning_weight = learning_weight
        self.engagement_weight = engagement_weight
        # See _score_conversations: off means the engagement rubric is not run
        # at all, only the learning rubric.
        self.score_engagement_judge = score_engagement_judge
        # A teacher turn cut off at max_tokens_per_turn scores 0 for that turn.
        self.zero_reward_on_truncation = zero_reward_on_truncation
        # Ablation knobs; see EngagementRewardConfig for what each one does.
        self.engagement_from_judge = engagement_from_judge
        self.per_turn_leak_gate = per_turn_leak_gate
        self.leak_gate_engagement = leak_gate_engagement
        if quit_scope not in ("start", "turn"):
            raise ValueError(f"reward.quit_scope must be start|turn, got {quit_scope!r}")
        self.quit_scope = quit_scope
        if engagement_from_judge and not score_engagement_judge:
            # Fail here rather than mid-run: per_turn_rewards raises on the
            # first unjudged turn if the rubric never ran.
            raise ValueError(
                "reward.engagement_from_judge requires "
                "reward.score_engagement_judge: the judged rubric must run to "
                "supply the engagement term. Set both."
            )


        self.teacher_model = ParallelvLLMInference(
            model_path=teacher_model_cfg.model_name_or_path,
            gpu_memory_utilization=teacher_model_cfg.vllm.gpu_memory_utilization,
            gpu_ids=teacher_model_cfg.vllm.gpu_ids,
            max_model_len=teacher_model_cfg.vllm.max_length,
            max_num_seqs=teacher_model_cfg.vllm.max_num_seqs,
            model_save_path=model_save_path,  # -> auto-reload on new checkpoint
            load_and_unload=False,
            enable_sleep_mode=False,
            enforce_eager=teacher_model_cfg.vllm.enforce_eager,
            # Must be False when weights arrive by shared memory; see
            # ModelvLLMConfig.enable_prefix_caching.
            enable_prefix_caching=getattr(
                teacher_model_cfg.vllm, "enable_prefix_caching", True
            ),
            use_v0=False,
            logging_enabled=log_file_path is not None,
            log_file_path=log_file_path,
            chat_template_kwargs=(
                dict(teacher_model_cfg.vllm.chat_template_kwargs)
                if getattr(teacher_model_cfg.vllm, "chat_template_kwargs", None)
                else None
            ),
            thinking_budget=getattr(teacher_model_cfg.vllm, "thinking_budget", 0),
        )

        # Overridable so a different simulator (see train_osim_classroom.py)
        # can swap the engine flags, tokenizer and stop tokens without
        # duplicating this whole constructor.
        self._setup_engagement_model(engagement_model_cfg)

        self.judge_model = ParallelvLLMInference(
            model_path=judge_model_cfg.model_name_or_path,
            gpu_memory_utilization=judge_model_cfg.vllm.gpu_memory_utilization,
            gpu_ids=judge_model_cfg.vllm.gpu_ids,
            max_model_len=judge_model_cfg.vllm.max_length,
            max_num_seqs=judge_model_cfg.vllm.max_num_seqs,
            model_save_path=None,
            load_and_unload=False,
            enable_sleep_mode=False,
            enforce_eager=judge_model_cfg.vllm.enforce_eager,
            use_v0=False,
            chat_template_kwargs={"reasoning_effort": "low"},
        )

        # Stop the teacher the moment it starts scripting a fake student
        # line inside its own turn (reward hack found in v1: fabricated
        # "User: ..." exchanges fooled the learning judge while the real
        # student never spoke).
        self.sampling_params_teacher = SamplingParams(
            temperature=teacher_model_cfg.vllm.temperature,
            top_k=teacher_model_cfg.vllm.top_k,
            top_p=teacher_model_cfg.vllm.top_p,
            max_tokens=generation_cfg.max_tokens_per_turn,
            stop=[
                "\nUser:", "\nStudent:", "\nHuman:", "\nLearner:",
                "\nuser:", "\nstudent:",
            ],
            # <|im_end|> (151645) ends every assistant turn in Qwen's chat
            # template, but a BASE checkpoint's eos_token_id is <|endoftext|>
            # (151643) ALONE -- it does not stop there and runs straight on into
            # the next role, emitting a fabricated "user\n..." turn. The string
            # stops above miss it: the model writes "user" with no colon, and
            # special tokens are stripped from the detokenised text they match
            # against. Stopping on the id is what actually holds.
            # No-op for instruct checkpoints, which already list 151645 as eos.
            stop_token_ids=[151645],
        )
        self.sampling_params_engagement = self._build_engagement_sampling_params(
            engagement_model_cfg, generation_cfg
        )
        self.sampling_params_judge = SamplingParams(
            temperature=judge_model_cfg.vllm.temperature,
            top_p=judge_model_cfg.vllm.top_p,
            max_tokens=generation_cfg.max_tokens_per_judge_attempt,
        )

        self.conversation_sets = []

    # ------------------------------------------------------------------
    # UserLM student turns (same construction as the eval classroom)
    # ------------------------------------------------------------------

    def _setup_engagement_model(self, engagement_model_cfg):
        """UserLM-8b: its chat template omits the BOS the Llama base expects,
        so userlm_mode renders the template and prepends BOS manually."""
        self.engagement_model = ParallelvLLMInference(
            model_path=engagement_model_cfg.model_name_or_path,
            gpu_memory_utilization=engagement_model_cfg.vllm.gpu_memory_utilization,
            gpu_ids=engagement_model_cfg.vllm.gpu_ids,
            max_model_len=engagement_model_cfg.vllm.max_length,
            max_num_seqs=engagement_model_cfg.vllm.max_num_seqs,
            model_save_path=None,
            load_and_unload=False,
            enable_sleep_mode=False,
            enforce_eager=True,
            use_v0=False,
            userlm_mode=True,  # render template + BOS, use .generate()
        )
        # local_model_path, not the raw id: transformers >=4.57.3 hits the Hub
        # API for any vocab >100k tokenizer and dies under HF_HUB_OFFLINE=1.
        self.engagement_tokenizer = AutoTokenizer.from_pretrained(
            local_model_path(engagement_model_cfg.model_name_or_path)
        )
        self.eot_id = self.engagement_tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self.endconv_id = self.engagement_tokenizer.convert_tokens_to_ids(
            END_CONV_TOKEN
        )

    def _build_engagement_sampling_params(self, engagement_model_cfg, generation_cfg):
        """UserLM per its model card; both <|eot_id|> and <|endconversation|>
        must stop generation or the model drifts into assistant-style text."""
        # Scoring params for the quit surprisal: prompt_logprobs=0 asks for the
        # logprob of each prompt token as actually written; max_tokens=1 because
        # nothing is generated, this is a prefill. Built here so it exists
        # before any rollout runs.
        self.sampling_params_quit_surprisal = SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=0
        )
        return SamplingParams(
            temperature=engagement_model_cfg.vllm.temperature,
            top_p=engagement_model_cfg.vllm.top_p,
            max_tokens=generation_cfg.max_tokens_per_turn,
            stop_token_ids=[self.eot_id, self.endconv_id],
        )

    def _opening_turn(self, conv: Conversation) -> str:
        return (
            f"Here's a problem I'm trying to solve:\n\n{conv.problem}"
            "\n\nCan you help me?"
        )

    def _build_userlm_messages(self, conv: Conversation):
        messages = [
            {"role": "system", "content": self.INTENT},
            {"role": "user", "content": self._opening_turn(conv)},
        ]
        for m in conv.conversation:
            role = "user" if m["role"] == "student" else "assistant"
            messages.append({"role": role, "content": _clean_for_userlm(m["content"])})
        return messages

    def _userlm_prompt_ids(self, conv: Conversation):
        """The exact token ids UserLM is sampled from for its next turn."""
        tok = self.engagement_tokenizer
        ids = tok.apply_chat_template(
            self._build_userlm_messages(conv), add_generation_prompt=True,
            tokenize=True, return_dict=False,
        )
        if hasattr(ids, "input_ids"):  # BatchEncoding (transformers v5)
            ids = ids["input_ids"]
        ids = list(ids)
        if tok.bos_token_id is not None and (
            not ids or ids[0] != tok.bos_token_id
        ):
            ids = [tok.bos_token_id] + ids
        return ids

    # Marker length in tokens: the unit quit surprisals are averaged over.
    N_MARKER_TOKENS = 1

    def _fits_simulator(self, ids):
        """A scoring prefill longer than the simulator engine's context raises
        inside vLLM and kills the whole rollout batch (seen once in
        v2-lrprobe-osim-lr1e-6: 8565 > 8192). Such a turn is scored None
        instead -- engagement 0 for that turn -- which is logged."""
        ok = len(ids) < int(self.engagement_model_cfg.vllm.max_length)
        if not ok:
            logger.warning(f"quit scoring skipped: prompt of {len(ids)} tokens "
                           f">= simulator context {self.engagement_model_cfg.vllm.max_length}")
        return ok

    def _quit_logp_after(self, items):
        """reward.quit_scope=turn: total log-prob of <|endconversation|>
        immediately after the reply the student actually wrote, one value per
        (conv, body) item; body is the sampled token ids with the stop token
        removed. None for an empty body (token-first quit or silence: only the
        start score applies). The prompt is the rollout prompt plus the
        sampled ids, so nothing is re-tokenised."""
        out = [None] * len(items)
        prompts, where = [], []
        for k, (conv, body) in enumerate(items):
            if not body:
                continue
            ids = self._userlm_prompt_ids(conv) + list(body) + [self.endconv_id]
            if not self._fits_simulator(ids):
                continue
            prompts.append({"prompt_token_ids": ids})
            where.append(k)
        if not prompts:
            return out
        responses = self.engagement_model.run_batch(
            prompts, self.sampling_params_quit_surprisal
        )
        for k, p, resp in zip(where, prompts, responses):
            plps = getattr(resp, "prompt_logprobs", None) or []
            entry = plps[-1] if plps else None
            lp = entry.get(p["prompt_token_ids"][-1]) if entry else None
            out[k] = lp.logprob if lp is not None else None
        return out

    def _reply_body(self, out):
        """What _quit_logp_after needs from a sampled reply: here, its token
        ids up to (not including) the first stop / end token."""
        ids = list(out.token_ids or [])
        for stop in (self.endconv_id, self.eot_id):
            if stop in ids:
                ids = ids[: ids.index(stop)]
        return ids

    def _apply_quit_scope(self, accepted):
        """Record the start score per turn and, under quit_scope=turn, replace
        the reward's surprisal with the whole-turn one. `accepted` holds
        (conv, body) for every reply that entered the transcript this round,
        in order, each having just appended its start score."""
        if not accepted:
            return
        lps = (self._quit_logp_after(accepted) if self.quit_scope == "turn"
               else [None] * len(accepted))
        for (conv, _), lp in zip(accepted, lps):
            s_start = conv.quit_surprisals[-1]
            conv.quit_surprisals_start.append(s_start)
            conv.quit_logp_after.append(lp)
            if self.quit_scope == "turn":
                conv.quit_surprisals[-1] = combine_quit_surprisal(
                    s_start, lp, self.N_MARKER_TOKENS
                )

    def _quit_surprisals(self, conversations):
        """Teacher-forced surprisal of the student walking out RIGHT NOW, one
        value per conversation, scored at the position the student's next reply
        would start from -- i.e. on exactly the prompt UserLM is about to be
        sampled with.

            s = -log P(<|endconversation|> | that prompt)

        High s = leaving is improbable = engaged. See
        judge_rewards.quit_surprisal_scalar for the [0,1] mapping.

        SIMPLER THAN OSIM'S. <|endconversation|> is a single ADDED token
        (id 128256), so the marker is appended by id to the rendered template:
        no string concatenation, so no boundary to re-tokenise and no slice to
        verify. The BOS prepend mirrors data_parallel_vllm's userlm_mode --
        UserLM's chat template omits the BOS its Llama-3.1 base expects, and
        scoring without it would use a prompt shape the rollout never sees.

        One prefill per student turn, no decoding.
        """
        prompts, skip = [], []
        for conv in conversations:
            ids = self._userlm_prompt_ids(conv) + [self.endconv_id]
            skip.append(not self._fits_simulator(ids))
            # Oversized: a 2-token stand-in keeps the batch aligned; scored None.
            prompts.append({"prompt_token_ids": ids[-2:] if skip[-1] else ids})

        responses = self.engagement_model.run_batch(
            prompts, self.sampling_params_quit_surprisal
        )
        out = []
        for p, resp in zip(prompts, responses):
            ids = p["prompt_token_ids"]
            plps = getattr(resp, "prompt_logprobs", None) or []
            # The worker trims prompt_logprobs to its tail, so index from the
            # END of the sequence rather than by absolute position. The marker
            # is the last token, so this is the last entry -- written the long
            # way to stay identical to the OSIM scorer.
            j = len(plps) - 1
            entry = plps[j] if 0 <= j < len(plps) else None
            lp = entry.get(ids[-1]) if entry else None
            out.append(-lp.logprob if lp is not None else None)
        return [None if sk else o for sk, o in zip(skip, out)]

    # Max resamples of a student turn that reads as assistant-drift before we
    # declare the drift persistent and truncate the dialogue.
    MAX_DRIFT_RESAMPLES = 2

    def _generate_student_turns(self, conversations):
        # Rejection-sample UserLM turns that drift into assistant persona:
        # drift is a bad stochastic sample (temp 1.0), so resampling usually
        # repairs it. Persistent drift is treated as a simulator failure: the
        # dialogue is truncated at that point and the drifted turn is NOT
        # added to the transcript (no reward can be earned from or after it).
        pending = list(conversations)
        for attempt in range(self.MAX_DRIFT_RESAMPLES + 1):
            if not pending:
                break
            prompts = [self._build_userlm_messages(c) for c in pending]
            # Scored BEFORE sampling, on the same prompt: the value belongs to
            # the tutor turn that elicited the reply, and must not depend on
            # which reply happened to be drawn. Resampled drift attempts see an
            # unchanged prompt, so the score is stable across attempts.
            surprisals = self._quit_surprisals(pending)
            responses = self.engagement_model.run_batch(
                prompts, self.sampling_params_engagement
            )
            retry = []
            accepted = []
            for conv, response, s_quit in zip(pending, responses, surprisals):
                out = response.outputs[0]
                raw = out.text
                clean = raw.replace(END_CONV_TOKEN, "").strip()
                explicit_end = (
                    out.stop_reason == self.endconv_id
                    or self.endconv_id in (out.token_ids or [])
                    or END_CONV_TOKEN in raw
                )
                # Blank turn == silent disengagement (student checked out).
                ended = explicit_end or clean == ""
                if not ended and looks_like_assistant(clean):
                    conv.drift_resamples += 1
                    if attempt < self.MAX_DRIFT_RESAMPLES:
                        retry.append(conv)
                    else:
                        conv.role_drifted = True
                        conv.state = ConversationState.END
                        logger.warning(
                            "Persistent assistant-drift after "
                            f"{self.MAX_DRIFT_RESAMPLES} resamples; truncating "
                            f"dialogue (problem: {conv.problem[:60]!r})"
                        )
                    continue
                conv.add_message(clean)
                # Aligned with the student turns, exactly like turn_scores:
                # appended only for turns that actually enter the transcript
                # (a drift-truncated turn is dropped above and never scored).
                conv.quit_surprisals.append(s_quit)
                accepted.append((conv, self._reply_body(out)))
                if ended:
                    conv.disengaged = True
                    conv.disengage_reason = "explicit" if explicit_end else "silence"
                    conv.state = ConversationState.END
            self._apply_quit_scope(accepted)
            pending = retry

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------

    def sample_conversations(self, problems, answers, meta: dict = {},
                             solutions=None):
        # solutions is positionally aligned with problems; None disables the
        # reference-solution block in the teacher prompt.
        sols = solutions if solutions is not None else [None] * len(problems)
        conversations = []
        for problem, answer, sol in zip(problems, answers, sols):
            conv = Conversation(
                problem, answer, self.generation_cfg,
                forced_type=ConversationType.GUIDED,
                reference_solution=sol,
            )
            conv.disengaged = False
            conv.disengage_reason = None
            conv.role_drifted = False
            conv.drift_resamples = 0
            # One quit-surprisal per student turn (v12 engagement signal).
            # Filled by the simulator subclass; stays empty for simulators that
            # do not score it, which falls back to the judged rubric.
            conv.quit_surprisals = []
            # Diagnostics, aligned with quit_surprisals: the start-of-reply
            # score and the after-reply marker log-prob (None unless
            # quit_scope=turn) that went into it.
            conv.quit_surprisals_start = []
            conv.quit_logp_after = []
            # One entry per TEACHER turn. A GUIDED dialogue is T0 S0 T1 S1 ...,
            # so teacher turn i elicits student turn i and these line up by
            # index with turn_scores -- except when the dialogue ends on a
            # teacher turn (a max_turns cap-hit), which leaves one extra entry
            # that no student turn matches and that carries no reward anyway.
            conv.teacher_truncated = []
            conv.teacher_turn_tokens = []
            conversations.append(conv)
        for conv in conversations:
            conv.start_conversation()

        round_counter = 1
        while any(
            c.state in (ConversationState.TEACHER_TURN, ConversationState.STUDENT_TURN)
            for c in conversations
        ):
            for state in (
                ConversationState.TEACHER_TURN,
                ConversationState.STUDENT_TURN,
            ):
                todo = [c for c in conversations if c.state == state]
                if not todo:
                    continue
                who = "Teacher" if state == ConversationState.TEACHER_TURN else "Student"
                logger.info(f"===== Turn {round_counter}: {who} ({len(todo)} convs) =====")
                start = time.time()
                if state == ConversationState.TEACHER_TURN:
                    prompts = [c.get_conversation() for c in todo]
                    responses = self.teacher_model.run_batch(
                        prompts, self.sampling_params_teacher, meta
                    )
                    for c, r in zip(todo, responses):
                        out = r.outputs[0]
                        # finish_reason == "length" means the turn was cut off
                        # mid-sentence at max_tokens_per_turn. Recorded from the
                        # engine rather than inferred from a token count, which
                        # would need re-tokenising and could be off by one.
                        c.teacher_truncated.append(
                            getattr(out, "finish_reason", None) == "length"
                        )
                        c.teacher_turn_tokens.append(len(out.token_ids or []))
                        c.add_message(out.text)
                else:
                    self._generate_student_turns(todo)
                round_counter += 1
                logger.info(f"Took {time.time() - start:.1f}s")

        # Judge scoring (engagement per student turn + terminal learning).
        logger.info("===== Judge scoring =====")
        start = time.time()
        self._score_conversations(conversations)
        logger.info(f"Judge scoring took {time.time() - start:.1f}s")

        for conv in conversations:
            conv.state = ConversationState.END

        gc.collect()
        torch.cuda.empty_cache()
        self.conversation_sets.append(conversations)
        return conversations

    # ------------------------------------------------------------------
    # Judge scoring
    # ------------------------------------------------------------------

    def _judge_batch_with_retry(self, messages, extractor, defaults):
        """Run judge on messages; one retry for unparsable outputs; then
        fall back to `defaults` (logged)."""
        if not messages:
            return []
        responses = self.judge_model.run_batch(messages, self.sampling_params_judge)
        parsed = [extractor(r.outputs[0].text) for r in responses]
        fail_idx = [i for i, p in enumerate(parsed) if p is None]
        if fail_idx:
            logger.info(f"Judge: retrying {len(fail_idx)} unparsable outputs")
            retry = self.judge_model.run_batch(
                [messages[i] for i in fail_idx], self.sampling_params_judge
            )
            for i, r in zip(fail_idx, retry):
                parsed[i] = extractor(r.outputs[0].text)
        n_default = sum(1 for p in parsed if p is None)
        if n_default:
            logger.warning(f"Judge: {n_default}/{len(parsed)} defaulted after retry")
        return [p if p is not None else dict(defaults) for p in parsed]

    def _score_conversations(self, conversations):
        """Judge every student turn.

        The LEARNING rubric always runs. The ENGAGEMENT rubric runs only if
        `score_engagement_judge` is set (default OFF as of v12): engagement is
        measured behaviourally now, and the rubric correlated +0.61 per turn
        with the learning score it sits next to, so running it bought a number
        that was neither used nor independent. Turning it off halves the judge
        calls per step.

        With it off, `turn_scores` still exists and stays index-aligned with
        `learning_turn_scores` -- it carries the per-turn `role_drift` flag
        (which the LEARNING judge also emits) and is marked `judged: False` so
        no consumer mistakes an unmeasured turn for a zero-scoring one.
        """
        score_eng = getattr(self, "score_engagement_judge", False)
        zero_on_trunc = getattr(self, "zero_reward_on_truncation", False)
        eng_msgs, eng_slots = [], []
        lrn_msgs, lrn_slots = [], []
        for conv in conversations:
            turns = conv._get_hidden_conversation()
            truncated = getattr(conv, "teacher_truncated", None) or []
            conv.turn_scores, conv.learning_turn_scores = [], []
            for i, m in enumerate(turns):
                if m["role"] != "student":
                    continue
                idx = len(conv.turn_scores)
                if m["content"].strip() == "":
                    # Blank turn: all-zero by rubric, no judge call needed.
                    conv.turn_scores.append(dict(ZERO_ENGAGEMENT_SCORES))
                    conv.learning_turn_scores.append(dict(ZERO_LEARNING_SCORES))
                    continue
                if zero_on_trunc and idx < len(truncated) and truncated[idx]:
                    # The tutor turn that elicited this reply was cut off at
                    # max_tokens_per_turn, so per_turn_rewards multiplies this
                    # turn's learning score by zero no matter what the judge
                    # says. Measured on v13's last 40 batches: 2846 of 8918
                    # learning-judge calls (31.9%) were on turns in exactly this
                    # state.
                    #
                    # The LEAK FLAG survives the skip. The rubric asks whether
                    # the TUTOR gave away the solution and shows the judge the
                    # whole transcript, so a leak in a skipped turn is still
                    # flagged when the NEXT turn is judged -- and per_turn_rewards
                    # zeroes learning from the leaking turn onward, which for the
                    # skipped turn it already does. The one thing lost is the
                    # dialogue-level tutor_leaked flag when the ONLY leak is on a
                    # truncated FINAL turn, which slightly under-reports
                    # server/leak_rate and affects no reward.
                    conv.turn_scores.append({
                        "judged": False, "role_drift": False, "tutor_leaked": False,
                    })
                    conv.learning_turn_scores.append({
                        **ZERO_LEARNING_SCORES, "judged": False,
                    })
                    continue
                if score_eng:
                    eng_msgs.append([
                        {"role": "system", "content": ENGAGEMENT_SYSTEM_PROMPT},
                        {"role": "user", "content": build_engagement_user_prompt(
                            turns[:i], m["content"])},
                    ])
                    eng_slots.append((conv, idx))
                lrn_msgs.append([
                    {"role": "system", "content": LEARNING_SYSTEM_PROMPT},
                    {"role": "user", "content": build_learning_user_prompt(
                        conv.problem, conv.answer, turns[:i], m["content"])},
                ])
                lrn_slots.append((conv, idx))
                conv.turn_scores.append(None)
                conv.learning_turn_scores.append(None)

        if score_eng:
            for (conv, idx), sc in zip(eng_slots, self._judge_batch_with_retry(
                    eng_msgs, extract_engagement_scores, DEFAULT_ENGAGEMENT_SCORES)):
                conv.turn_scores[idx] = sc
        for (conv, idx), sc in zip(lrn_slots, self._judge_batch_with_retry(
                lrn_msgs, extract_learning_scores, DEFAULT_LEARNING_SCORES)):
            conv.learning_turn_scores[idx] = sc
        if not score_eng:
            # Mirror the learning judge's drift flag into the turn_scores slot
            # so drift accounting and the trainer's turn enumeration are
            # unaffected by the rubric being off.
            for conv in conversations:
                for idx, lsc in enumerate(conv.learning_turn_scores):
                    if conv.turn_scores[idx] is None:
                        conv.turn_scores[idx] = {
                            "judged": False,
                            "role_drift": bool((lsc or {}).get("role_drift", False)),
                            "tutor_leaked": bool((lsc or {}).get("tutor_leaked", False)),
                        }

        # Dialogue-level roll-ups kept for logging/back-compat: the leak flag is
        # now true if ANY turn flagged it, and learning_scores is the mean of
        # the per-turn learning dims.
        for conv in conversations:
            # Unjudged turns (skipped above) carry zeros only as safe filler and
            # must not drag the dialogue mean down: this stays "mean over the
            # turns actually scored". NOTE that changes the POPULATION behind
            # server/learning_reward_mean versus v9-v14, where truncated turns
            # were judged and counted. The training-relevant metric,
            # per_turn_learning_mean, is unaffected -- it already reflects the
            # zeroing.
            lts = [x for x in conv.learning_turn_scores
                   if x and x.get("judged", True)]
            conv.learning_scores = {
                d: (sum(x[d] for x in lts) / len(lts)) if lts else 0
                for d in LEARNING_DIMS
            }
            conv.learning_scores["tutor_leaked"] = any(
                x.get("tutor_leaked", False) for x in lts)


    # ------------------------------------------------------------------
    # Rewards (called by the server endpoints)
    # ------------------------------------------------------------------

    def get_per_turn_rewards(self, conversation: Conversation):
        """One reward per student turn. No leak gate and no participation gate:
        both are trajectory-level multipliers that cannot be attributed to a
        single turn."""
        # engagement_from_judge: withhold the surprisals so per_turn_rewards
        # falls back to the judged rubric for the engagement term.
        qs = (None if self.engagement_from_judge
              else getattr(conversation, "quit_surprisals", None) or None)
        tr = (getattr(conversation, "teacher_truncated", None)
              if self.zero_reward_on_truncation else None) or None
        return per_turn_rewards(
            getattr(conversation, "turn_scores", []),
            getattr(conversation, "learning_turn_scores", []),
            learning_weight=self.learning_weight,
            engagement_weight=self.engagement_weight,
            quit_surprisals=qs,
            teacher_truncated=tr,
            leak_gate=self.per_turn_leak_gate,
            leak_gate_engagement=self.leak_gate_engagement,
        )

    def get_engagement_reward(self, conversation: Conversation) -> float:
        """Dialogue-level engagement in [0,1].

        v12: the mean over student turns of quit_surprisal_scalar, i.e. the same
        quantity the per-turn reward uses. Deliberately reported under the SAME
        name as before so the wandb series is continuous -- it is the same
        construct measured differently, not a new metric.

        Falls back to the judged rubric when no surprisals were recorded (other
        simulators, or replaying a pre-v12 rollout). The judged path keeps its
        max_student_turns normalisation: max_turns counts TOTAL messages and is
        only checked after a teacher turn, so a teacher-first GUIDED dialogue
        affords max_turns//2 student turns.
        """
        qs = getattr(conversation, "quit_surprisals", None)
        if qs:
            vals = [quit_surprisal_scalar(s) for s in qs]
            return sum(vals) / len(vals)
        return engagement_scalar(
            getattr(conversation, "turn_scores", []),
            max_student_turns=self.generation_cfg.max_turns // 2,
        )

    def get_learning_reward(self, conversation: Conversation) -> float:
        scores = getattr(conversation, "learning_scores", None)
        raw = learning_scalar(scores)
        # Leak gate: a tutor that gives the solution away forfeits learning
        # credit (multiplier configurable via reward.leak_multiplier).
        if scores is not None and scores.get("tutor_leaked", False):
            raw *= self.leak_multiplier
        # Participation gate (discrete stand-in for the paper's survival
        # factor): learning only counts if the real student took part.
        # 0 non-empty student turns -> 0, 1 -> half credit, >=2 -> full.
        n_real = sum(
            1
            for m in conversation.conversation
            if m["role"] == "student" and m["content"].strip()
        )
        return raw * min(1.0, n_real / 2.0)
