"""TrainOsimClassroom: the GRPO rollout/reward environment with OdysSim
(cmu-lti/osim-8b) as the in-dialogue student instead of UserLM-8b.

Subclasses TrainEngagementClassroom and overrides only the simulator-specific
pieces, so the reward path (per-turn engagement judge, terminal learning judge,
participation gate, leak flag, dialogue dumps) stays byte-identical between the
two simulators and the pair is a controlled comparison.

Four differences, all forced by how OSIM works (see PROMPTS.md):

1. ROLE MAPPING IS INVERTED. UserLM occupies the `user` role with the tutor as
   `assistant`. OSIM imitates the human but *generates* the `assistant` role,
   so the tutor becomes `user` and the student's own turns become `assistant`.

2. THE PROBLEM ENTERS VIA THE SYSTEM SLOT, not a synthetic student-first
   opening. UserLM needed that opening to stay in its student-first training
   distribution; OSIM does not, because a GUIDED dialogue is already
   teacher-first. But the problem still has to reach the student: measured,
   relying on the tutor to restate it drops grounding to 0.21 (the student
   invents its own problem) because the tutor fully restates only 26% of the
   time.

3. NO TERMINATION TOKEN IN THE VOCABULARY. OSIM's vocabulary is stock Qwen3;
   P(<|im_end|>) at the next-turn position is ~1e-11, so it never ends a
   conversation that way. Instead the PERSONA grants it the literal string
   "<end_of_conversation>" (6 BPE tokens, not a special token), and from v8 on
   the student is the party allowed to walk out while the tutor is not.
   Measured on v10/v11 rollouts, the student emits it in ~17% of turns, ending
   roughly 70% of dialogues.

   Termination detection USED to be textual sign-off only, which recorded 0.8%
   of dialogues as disengaged while the marker was ending ~70% of them -- the
   dialogue did stop (Conversation.add_message sees the marker and moves to
   JUDGE_TURN) but `disengaged`/`disengage_reason` were never set, so every
   metric keyed on them read a 0.8% shadow of the real rate. Fixed below.

   From v12 engagement is no longer a graded judge score but the surprisal of
   this very marker -- see _quit_surprisals and judge_rewards.per_turn_rewards.

4. `userlm_mode=False`. That flag exists only to prepend the BOS UserLM's chat
   template omits; OSIM is stock Qwen3 ChatML and takes the normal chat path.

Assistant-drift resampling is inherited unchanged. The drift regex was tuned on
UserLM's Llama idioms and fires on 0/1920 OSIM turns measured so far, which may
mean OSIM does not drift in early turns or may mean the regex is blind to its
idioms -- the judge's `role_drift` flag is the backstop either way.
"""
import os

from transformers import AutoTokenizer
from vllm import SamplingParams

from src.classroom import Conversation, ConversationState
from src.vllm.data_parallel_vllm import ParallelvLLMInference
from src.utils.utils import local_model_path
from engagement_classroom import _clean_for_userlm
from osim_classroom import looks_like_signoff
from train_engagement_classroom import TrainEngagementClassroom, looks_like_assistant

import logging
import math

logger = logging.getLogger(__name__)

DEFAULT_PERSONA = "prompt_templates/personas/osim_disengaged.txt"

# The literal the persona grants the student. Not a special token: it tokenises
# to 6 pieces ['<','end','_of','_con','versation','>'], which is why the
# engagement signal is a sequence score and not a single logit read.
END_MARKER = "<end_of_conversation>"


class TrainOsimClassroom(TrainEngagementClassroom):
    def __init__(self, *args, persona_path: str = DEFAULT_PERSONA, **kwargs):
        # Persona must exist before super().__init__ runs, because the engine
        # setup hook it calls is overridden below.
        with open(persona_path) as f:
            self.persona = f.read().strip()
        self.persona_path = persona_path
        super().__init__(*args, **kwargs)
        logger.info(f"TrainOsimClassroom: persona={persona_path}")

    # ------------------------------------------------------------------
    # Simulator setup (hooks from the parent constructor)
    # ------------------------------------------------------------------

    def _setup_engagement_model(self, engagement_model_cfg):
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
            userlm_mode=False,  # stock Qwen3 ChatML -> normal chat path
        )
        # See src/utils/utils.local_model_path -- same offline-mode trap as the
        # UserLM arm; Qwen3-8B's vocab is over the 100k threshold too.
        self.engagement_tokenizer = AutoTokenizer.from_pretrained(
            local_model_path(engagement_model_cfg.model_name_or_path)
        )
        # No conversation-end token exists; only <|im_end|> ends a turn, and
        # vLLM stops on it via the tokenizer's eos by default.
        self.eot_id = self.engagement_tokenizer.eos_token_id
        self.endconv_id = None

    def _build_engagement_sampling_params(self, engagement_model_cfg, generation_cfg):
        # Scoring params: prompt_logprobs=0 asks for the logprob of each prompt
        # token as actually written; max_tokens=1 because nothing is generated,
        # this is a prefill. Built here so it exists before any rollout runs.
        self.sampling_params_quit_surprisal = SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=0
        )
        return SamplingParams(
            temperature=engagement_model_cfg.vllm.temperature,
            top_p=engagement_model_cfg.vllm.top_p,
            max_tokens=generation_cfg.max_tokens_per_turn,
        )

    # ------------------------------------------------------------------
    # OSIM's view of the dialogue
    # ------------------------------------------------------------------

    def _build_osim_messages(self, conv: Conversation):
        system = (
            f"{self.persona}\n\nThe problem you are working on:\n\n{conv.problem}"
        )
        messages = [{"role": "system", "content": system}]
        for m in conv.conversation:
            role = "assistant" if m["role"] == "student" else "user"
            messages.append({"role": role, "content": _clean_for_userlm(m["content"])})
        return messages

    def _quit_surprisals(self, conversations):
        """Teacher-forced surprisal of the student walking out RIGHT NOW, one
        value per conversation, scored at the position the student's next reply
        would start from -- i.e. on exactly the prompt the simulator is about to
        be sampled with.

            s = -(1/|m|) * sum log P(marker tokens | that prompt)

        High s = leaving is improbable = engaged. This is the v12 engagement
        reward; see judge_rewards.quit_surprisal_scalar for the [0,1] mapping
        and the calibration behind it.

        One prefill per student turn, no decoding: measured ~13 items/s, so ~200
        scores per training step cost seconds against a ~10-minute step.
        """
        tok = self.engagement_tokenizer
        prompts = []
        for conv in conversations:
            msgs = self._build_osim_messages(conv)
            prefix = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            ids_prefix = tok.encode(prefix, add_special_tokens=False)
            ids_full = tok.encode(prefix + END_MARKER, add_special_tokens=False)
            # Appending text can re-tokenise the boundary; verify the prefix
            # survived, else fall back to the longest shared run. Getting this
            # wrong shifts the scored slice by a token, silently.
            cut = len(ids_prefix)
            if ids_full[:cut] != ids_prefix:
                cut = 0
                for a, b in zip(ids_prefix, ids_full):
                    if a != b:
                        break
                    cut += 1
            if not self._fits_simulator(ids_full):
                # 2-token stand-in keeps the batch aligned; scored None below.
                prompts.append({"prompt_token_ids": ids_full[-2:], "_cut": 2, "_skip": True})
                continue
            prompts.append({"prompt_token_ids": ids_full, "_cut": cut})
        cuts = [p.pop("_cut") for p in prompts]
        skips = [p.pop("_skip", False) for p in prompts]

        responses = self.engagement_model.run_batch(
            prompts, self.sampling_params_quit_surprisal
        )
        out = []
        for cut, p, resp in zip(cuts, prompts, responses):
            ids = p["prompt_token_ids"]
            plps = getattr(resp, "prompt_logprobs", None) or []
            # The worker trims prompt_logprobs to its tail, so index from the
            # END of the sequence rather than from absolute positions.
            n_tail = len(plps)
            lps = []
            for pos in range(cut, len(ids)):
                j = pos - (len(ids) - n_tail)
                if j < 0 or j >= n_tail or not plps[j]:
                    continue
                entry = plps[j].get(ids[pos])
                if entry is not None:
                    lps.append(entry.logprob)
            out.append(-sum(lps) / len(lps) if lps else None)
        return [None if sk else o for sk, o in zip(skips, out)]

    # Separators a marker written after text may follow. p_after sums over
    # them: the transcripts strip the marker, so which one OSIM uses is not
    # recorded, and " <" is a single BPE token while "<" is another -- scoring
    # only one would miss the others' mass.
    AFTER_REPLY_SEPARATORS = ("", " ", "\n", "\n\n")

    @property
    def N_MARKER_TOKENS(self):
        if not hasattr(self, "_n_marker_tokens"):
            self._n_marker_tokens = len(self.engagement_tokenizer.encode(
                END_MARKER, add_special_tokens=False))
        return self._n_marker_tokens

    def _reply_body(self, out):
        """The reply's own text up to the marker (rstripped); "" for a
        marker-first quit or silence."""
        return out.text.split(END_MARKER)[0].rstrip()

    def _quit_logp_after(self, items):
        """reward.quit_scope=turn: log P(marker right after the reply's text),
        logsumexp over AFTER_REPLY_SEPARATORS, the separator's own tokens
        included in each term. None for an empty body. Same boundary-safe
        slicing as _quit_surprisals."""
        tok = self.engagement_tokenizer
        prompts, owners = [], []
        for k, (conv, body) in enumerate(items):
            if not body:
                continue
            prefix = tok.apply_chat_template(
                self._build_osim_messages(conv), tokenize=False,
                add_generation_prompt=True,
            ) + body
            ids_prefix = tok.encode(prefix, add_special_tokens=False)
            for sep in self.AFTER_REPLY_SEPARATORS:
                ids_full = tok.encode(prefix + sep + END_MARKER, add_special_tokens=False)
                cut = 0
                for a, b in zip(ids_prefix, ids_full):
                    if a != b:
                        break
                    cut += 1
                if not self._fits_simulator(ids_full):
                    continue
                prompts.append({"prompt_token_ids": ids_full, "_cut": cut})
                owners.append(k)
        out = [None] * len(items)
        if not prompts:
            return out
        cuts = [p.pop("_cut") for p in prompts]
        responses = self.engagement_model.run_batch(
            prompts, self.sampling_params_quit_surprisal
        )
        terms = {}
        for k, cut, p, resp in zip(owners, cuts, prompts, responses):
            ids = p["prompt_token_ids"]
            plps = getattr(resp, "prompt_logprobs", None) or []
            n_tail = len(plps)
            total, ok = 0.0, True
            for pos in range(cut, len(ids)):
                j = pos - (len(ids) - n_tail)
                entry = plps[j].get(ids[pos]) if 0 <= j < n_tail and plps[j] else None
                if entry is None:
                    ok = False
                    break
                total += entry.logprob
            if ok:
                terms.setdefault(k, []).append(total)
        for k, ts in terms.items():
            m = max(ts)
            out[k] = m + math.log(sum(math.exp(t - m) for t in ts))
        return out

    def _generate_student_turns(self, conversations):
        """Same rejection-sampling structure as the parent, with the UserLM
        end-token logic replaced by marker / sign-off detection, plus the
        quit-surprisal engagement score for the turn about to be generated."""
        pending = list(conversations)
        for attempt in range(self.MAX_DRIFT_RESAMPLES + 1):
            if not pending:
                break
            prompts = [self._build_osim_messages(c) for c in pending]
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
                clean = response.outputs[0].text.strip()
                # Three ways to leave: the marker the persona grants, an
                # explicit textual sign-off, or silence. The marker was missing
                # here until v12 -- the dialogue still ended (add_message sees
                # it) but `disengaged` was never set, under-reporting the rate
                # by ~70x.
                left_marker = END_MARKER in clean
                ended = clean == "" or left_marker or looks_like_signoff(clean)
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
                accepted.append((conv, self._reply_body(response.outputs[0])))
                if ended:
                    conv.disengaged = True
                    if clean == "":
                        conv.disengage_reason = "silence"
                    elif left_marker:
                        conv.disengage_reason = "marker"
                    else:
                        conv.disengage_reason = "signoff"
                    conv.state = ConversationState.END
            self._apply_quit_scope(accepted)
            pending = retry
