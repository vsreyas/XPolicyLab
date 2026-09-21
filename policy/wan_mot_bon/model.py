"""XPolicyLab adapter for batch_value_learning's best-of-N MoT policy.

Composes two already-built batch_value_learning components (both imported, never reimplemented
here — see each module for its own contract):

  - `openpi.policies.robodojo_eval_codec.RoboDojoEvalCodec` converts between XPolicyLab's live
    per-step observation dict and the MoT model's `observation_video`/`state`/`prompt` inputs, and
    inverts a predicted action chunk back into the live per-arm action dicts.
  - `openpi.policies.best_of_n_mot_policy.BestOfNMotPolicy` runs the flow-BC action expert (and,
    optionally, a value expert for best-of-N scoring) and returns the selected action chunk.

There is no adapter-side prompt-embedding lookup: the flow config's own input transforms already
run a `PromptTextEmbeddingLookup` over `deploy.yml`'s `text_embeddings_dirs` (threaded through via
`BestOfNMotPolicy.from_checkpoints(text_embeddings_dirs=...)`, which replaces — not merges with —
the flow config's registered store), and unconditionally overwrite `data["text_embeddings"]`
inside `infer()`. A second, adapter-side lookup here would just be clobbered; see
`best_of_n_mot_policy`'s module docstring for `_with_text_embeddings_dirs`.

This module only wires those two together; it holds no modeling logic of its own.
"""

import json
from typing import Any
import uuid

import numpy as np
from openpi.policies import best_of_n_mot_policy as _bon, robodojo_eval_codec as _codec
from openpi.training import config as _training_config

from XPolicyLab.model_template import ModelTemplate

# The live protocol's per-arm gripper field is `{prefix}ee_joint_state` (confirmed against
# env/observation_manager/obs_manager.py's `robot_manager.process_name(robot.gripper_name)` output
# and env/robot_manager/robot_manager.py's `validate_action_dict` expected-key table in
# src/eval_client/eval_env.py, both in the RoboDojo repo) — not `RoboDojoEvalCodecConfig`'s own
# `gripper_key` default of `"gripper_state"`, which its module docstring flags as an open question.
_GRIPPER_KEY = "ee_joint_state"

# Mirrors `RoboDojoEvalCodecConfig.action_space`'s `Literal["native_16d", "unified_20d"]` (restated
# as a bare tuple rather than imported so an unrecognized `codec_action_space` in deploy.yml fails
# with this adapter's own error message instead of a typing-internal one from the codec's dataclass
# construction).
_CODEC_ACTION_SPACES = ("native_16d", "unified_20d")


def _format_q_value_summary(
    *,
    episode_index: int,
    episode_call_index: int,
    selected_index: int,
    q_values: np.ndarray,
    env_idx: int | None = None,
) -> str:
    """One compact stdout line per best-of-N inference call.

    `env_idx` is only set under batched eval (see `Model.get_action_batch`); the single-env path
    (`Model.get_action`) always passes `env_idx=None`, which omits the field entirely and keeps
    this line byte-identical to before batched eval existed.
    """
    env_field = "" if env_idx is None else f"env={env_idx} "
    return (
        f"[wan_mot_bon] {env_field}episode={episode_index} call={episode_call_index} selected={selected_index} "
        f"q={float(q_values[selected_index]):.4f} min={float(np.min(q_values)):.4f} "
        f"mean={float(np.mean(q_values)):.4f} max={float(np.max(q_values)):.4f}"
    )


def _format_q_value_log_entry(
    *,
    episode_index: int,
    episode_call_index: int,
    global_call_index: int,
    process_run_id: str,
    q_values: np.ndarray,
    selected_index: int,
    selection: str,
    softmax_temperature: float,
    num_samples: int,
    prompt: str,
    env_idx: int | None = None,
) -> str:
    """Serialize one best-of-N inference call to a single JSONL line for `bon_q_log_path`.

    `q_values` arrives as a numpy float32 array, which `json.dumps` cannot serialize directly;
    its elements are cast to plain Python floats first.

    Under batched eval, `episode_index` counts `Model.reset()` calls, and the harness calls
    `reset()` twice per eval round (once via `EvalEnv.reset`, once via the driver's own
    `model_client.call(func_name="reset")` at the top of `deploy.py`'s `eval_one_episode_batch`) --
    so several environments running concurrently in one round share the same `episode_index`, and
    it does not by itself identify an episode. An episode is properly identified by the pair
    (reset-round, `env_idx`); within one batched `get_action_batch` call every environment's log
    line additionally shares one `global_call_index`/`episode_call_index` pair (both counters
    advance once per call, not once per environment -- see `Model.get_action_batch`). Neither
    counter is unique across server restarts: both reset to 0 at the top of a fresh
    `Model.__init__`, so entries from more than one process lifetime appended to the same
    `bon_q_log_path` would otherwise collide on `(global_call_index, env_idx)`. `process_run_id` (a
    UUID generated once in `Model.__init__`, shared by every entry that process writes) makes
    `(process_run_id, global_call_index, env_idx)` the entry's true unique key. `env_idx` is only
    added to the payload when not None; single-env JSONL lines omit that key.
    """
    entry = {
        "episode_index": episode_index,
        "episode_call_index": episode_call_index,
        "global_call_index": global_call_index,
        "process_run_id": process_run_id,
        "q_values": [float(value) for value in q_values],
        "selected_index": int(selected_index),
        "selection": selection,
        "softmax_temperature": softmax_temperature,
        "num_samples": num_samples,
        "prompt": prompt,
    }
    if env_idx is not None:
        entry["env_idx"] = env_idx
    return json.dumps(entry)


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.model_cfg = model_cfg

        self._diagnostics_enabled = bool(model_cfg.get("diagnostics_enabled", False))
        self._diagnostics_decode_future = bool(model_cfg.get("diagnostics_decode_future", True))

        action_type = model_cfg.get("action_type")
        if action_type is not None and action_type != "ee":
            raise ValueError(
                f"wan_mot_bon only supports action_type='ee' (the MoT model's trained action space "
                f"is end-effector pose + gripper); got action_type={action_type!r}."
            )

        codec_action_space = model_cfg.get("codec_action_space", "native_16d")
        if codec_action_space not in _CODEC_ACTION_SPACES:
            raise ValueError(
                f"wan_mot_bon requires 'codec_action_space' to be one of {_CODEC_ACTION_SPACES}, got "
                f"{codec_action_space!r}."
            )
        self._codec_action_space = codec_action_space

        flow_train_config = model_cfg.get("flow_train_config")
        flow_checkpoint_dir = model_cfg.get("flow_checkpoint_dir")
        if not flow_train_config or not flow_checkpoint_dir:
            raise ValueError(
                "wan_mot_bon requires both 'flow_train_config' and 'flow_checkpoint_dir' to be set "
                "in deploy.yml (flow_checkpoint_dir is null by default and must be pointed at a real "
                f"checkpoint directory before serving). Got flow_train_config={flow_train_config!r}, "
                f"flow_checkpoint_dir={flow_checkpoint_dir!r}."
            )

        value_train_config = model_cfg.get("value_train_config")
        value_checkpoint_dir = model_cfg.get("value_checkpoint_dir")
        if bool(value_train_config) != bool(value_checkpoint_dir):
            raise ValueError(
                "wan_mot_bon requires 'value_train_config' and 'value_checkpoint_dir' to be set "
                "together in deploy.yml (both or neither; leave both null for BC-only mode). Got "
                f"value_train_config={value_train_config!r}, value_checkpoint_dir={value_checkpoint_dir!r}."
            )

        bon_num_samples = int(model_cfg.get("bon_num_samples", 1))
        bon_selection = model_cfg.get("bon_selection", "argmax")
        bon_softmax_temperature = float(model_cfg.get("bon_softmax_temperature", 1.0))
        self._bon_num_samples = bon_num_samples
        self._bon_selection = bon_selection
        self._bon_softmax_temperature = bon_softmax_temperature
        self._q_log_path = model_cfg.get("bon_q_log_path")
        if self._q_log_path is not None:
            # bon_q_log_path is appended to throughout eval (see _infer_action_steps), so an
            # unwritable or missing-parent path must fail here at server startup: raised from the
            # first inference call instead, it would surface inside the harness's generic
            # adapter-exception handler, which advances the seed manager and continues -- letting a
            # whole benchmark "complete" having logged nothing.
            try:
                with open(self._q_log_path, "a"):
                    pass
            except OSError as exc:
                raise ValueError(
                    f"wan_mot_bon could not open bon_q_log_path={self._q_log_path!r} for appending "
                    f"(this path is appended to throughout eval, once per best-of-N inference call): {exc}"
                ) from exc
        self._process_run_id = uuid.uuid4().hex

        text_embeddings_dirs = model_cfg.get("text_embeddings_dirs")
        if not text_embeddings_dirs:
            raise ValueError(
                "wan_mot_bon requires a non-empty 'text_embeddings_dirs' list in deploy.yml (the "
                "precomputed Wan2.2 text-embedding store(s) to look prompts up in)."
            )

        execute_horizon = model_cfg.get("execute_horizon")
        if execute_horizon is not None:
            execute_horizon = int(execute_horizon)
            if execute_horizon <= 0:
                raise ValueError(f"execute_horizon must be a positive integer or null, got {execute_horizon}")
        self._execute_horizon = execute_horizon

        seed = model_cfg.get("seed")

        # IDM (dataset_t0) video-generation stage knobs, independent of the action-stage sampling
        # above. Only forwarded when set: an empty video_sample_kwargs is equivalent to None for
        # BestOfNMotPolicy.from_checkpoints (its own guard raises on a non-empty dict when neither
        # flow_train_config nor value_train_config declares expert_video_conditioning="dataset_t0"),
        # so a BC-only deploy.yml with both knobs left null never has to know this key exists.
        idm_video_num_steps = model_cfg.get("idm_video_num_steps")
        idm_video_cfg_scale = model_cfg.get("idm_video_cfg_scale")
        action_num_steps = model_cfg.get("action_num_steps")
        action_cfg_scale = model_cfg.get("action_cfg_scale")
        sample_kwargs: dict[str, Any] = {}
        if action_num_steps is not None:
            action_num_steps = int(action_num_steps)
            if action_num_steps <= 0:
                raise ValueError(f"action_num_steps must be a positive integer or null, got {action_num_steps}")
            sample_kwargs["num_inference_steps_override"] = action_num_steps
        if action_cfg_scale is not None:
            sample_kwargs["classifier_free_guidance_scale"] = float(action_cfg_scale)
        video_sample_kwargs: dict[str, Any] = {}
        if idm_video_num_steps is not None:
            idm_video_num_steps = int(idm_video_num_steps)
            if idm_video_num_steps <= 0:
                raise ValueError(f"idm_video_num_steps must be a positive integer or null, got {idm_video_num_steps}")
            video_sample_kwargs["num_inference_steps_override"] = idm_video_num_steps
        if idm_video_cfg_scale is not None:
            video_sample_kwargs["classifier_free_guidance_scale"] = float(idm_video_cfg_scale)

        # RoboDojoEvalCodecConfig's composite_height/composite_width class defaults (384x256) only
        # match the BASE RoboDojo MoT image-view geometry -- several registered config families
        # (notably every "..._mixed_action_3s" one, which this deploy.yml's flow_train_config may
        # name) override observation_video's composite size per-config (e.g. 448x544). Deriving it
        # here from the actually-registered flow TrainConfig, rather than trusting the codec's
        # class defaults, is what keeps observation_video's composite resolution matching what the
        # joint VAE encode inside best_of_n_mot_policy/joint_wan_model actually expects -- getting
        # this wrong doesn't raise here; it raises much later, as a shape-mismatch concatenate deep
        # inside openpi.video_prediction.joint_wan_model, the first time video generation runs.
        flow_config = _training_config.get_config(flow_train_config)
        composite_height, composite_width = _codec.resolve_observation_video_composite_size(flow_config)
        self._composite_height = composite_height
        self._composite_width = composite_width

        self._codec = _codec.RoboDojoEvalCodec(
            _codec.RoboDojoEvalCodecConfig(
                gripper_key=_GRIPPER_KEY,
                action_space=self._codec_action_space,
                composite_height=composite_height,
                composite_width=composite_width,
            )
        )
        self._policy = _bon.BestOfNMotPolicy.from_checkpoints(
            flow_train_config,
            flow_checkpoint_dir,
            # Pass the value pair only when a checkpoint dir is actually set: the coherence check
            # above already guarantees value_checkpoint_dir set <=> value_train_config set, so this
            # is equivalent to passing both unconditionally, but it stays correct even if that
            # invariant is ever loosened above (from_checkpoints itself still fail-fasts on a
            # name-without-dir or dir-without-name split).
            value_config_name=value_train_config if value_checkpoint_dir else None,
            value_checkpoint_dir=value_checkpoint_dir if value_checkpoint_dir else None,
            num_samples=bon_num_samples,
            selection=bon_selection,
            softmax_temperature=bon_softmax_temperature,
            seed=int(seed) if seed is not None else 0,
            sample_kwargs=sample_kwargs or None,
            text_embeddings_dirs=tuple(text_embeddings_dirs),
            video_sample_kwargs=video_sample_kwargs or None,
            enable_diagnostic_future_generation=self._diagnostics_enabled,
        )

        self._latest_obs: dict[str, Any] | None = None
        # Batched-eval state (see update_obs_batch/get_action_batch): one codec and one stored
        # observation per environment, plus the ordered env-index list the last update_obs_batch
        # call was keyed on. All three are None until the first update_obs_batch call of a round
        # (the environment count/index set is not known until then) and are cleared again by
        # reset() so the next round rebuilds a fresh codec per environment.
        self._batch_codecs: dict[int, _codec.RoboDojoEvalCodec] | None = None
        self._batch_observations: dict[int, dict[str, Any]] | None = None
        self._batch_env_idx_list: list[int] | None = None
        self._latest_diagnostics_by_env: dict[int | None, dict[str, Any]] = {}
        # -1 so the first reset() (RPC-called at the top of every eval episode, before any
        # get_action()) brings this to episode 0 rather than 1.
        self._episode_index = -1
        self._episode_call_index = 0
        self._global_call_index = 0
        print(
            f"[Model] wan_mot_bon initialized: flow={flow_train_config!r}, value={value_train_config!r}, "
            f"num_samples={bon_num_samples}, execute_horizon={self._execute_horizon!r}"
        )

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._latest_obs = obs

    def get_action(self) -> list[dict[str, Any]]:
        if self._latest_obs is None:
            raise RuntimeError("get_action() called before update_obs(); no observation to act on")
        action_steps = self._infer_action_steps(self._codec, self._latest_obs, env_idx=None)
        self._episode_call_index += 1
        self._global_call_index += 1
        return action_steps

    def _infer_action_steps(
        self, codec: _codec.RoboDojoEvalCodec, obs: dict[str, Any], *, env_idx: int | None
    ) -> list[dict[str, Any]]:
        """Run one inference call for a single environment's codec and observation.

        Shared by the single-env `get_action` (one call, `env_idx=None`) and the per-env loop
        inside `get_action_batch` (one call per environment, `env_idx` set). Reads
        `self._global_call_index`/`self._episode_call_index` for the q-log but does not increment
        either: both counters must advance exactly once per `get_action`/`get_action_batch` call,
        not once per environment inside a batched call, so the increment is owned by the two
        public methods that call this one (see `get_action_batch`'s docstring).
        """
        encoded = codec.encode_observation(obs)
        # No adapter-side embedding lookup: BestOfNMotPolicy.infer()'s own input transform runs a
        # PromptTextEmbeddingLookup over deploy.yml's text_embeddings_dirs (threaded through at
        # construction) and raises KeyError itself on an unknown prompt.
        if self._diagnostics_enabled:
            diagnostics = self._policy.infer_with_diagnostics(
                encoded,
                decode_future=self._diagnostics_decode_future,
            )
            result = {
                "actions": np.asarray(diagnostics.selected_actions),
                "q_values": None if diagnostics.q_values is None else np.asarray(diagnostics.q_values),
                "selected_index": diagnostics.selected_index,
            }
            self._latest_diagnostics_by_env[env_idx] = self._serialize_diagnostics(encoded, diagnostics)
        else:
            result = self._policy.infer(encoded)
        # q_values is None in BC-only mode (BestOfNMotPolicy.infer(): no value model loaded, so
        # there is no scoring/selection to log); best-of-N mode always returns an array here.
        q_values = result.get("q_values")
        if q_values is not None:
            selected_index = result["selected_index"]
            print(
                _format_q_value_summary(
                    episode_index=self._episode_index,
                    episode_call_index=self._episode_call_index,
                    selected_index=selected_index,
                    q_values=q_values,
                    env_idx=env_idx,
                )
            )
            if self._q_log_path is not None:
                entry = _format_q_value_log_entry(
                    episode_index=self._episode_index,
                    episode_call_index=self._episode_call_index,
                    global_call_index=self._global_call_index,
                    process_run_id=self._process_run_id,
                    q_values=q_values,
                    selected_index=selected_index,
                    selection=self._bon_selection,
                    softmax_temperature=self._bon_softmax_temperature,
                    num_samples=self._bon_num_samples,
                    prompt=encoded["prompt"],
                    env_idx=env_idx,
                )
                # Open/append/flush per line (rather than holding one handle for the server's
                # lifetime) so a crashed eval still leaves every prior call's entry on disk.
                with open(self._q_log_path, "a") as log_file:
                    log_file.write(entry + "\n")
                    log_file.flush()

        decoded_steps = codec.decode_action_chunk(result["actions"])

        horizon = len(decoded_steps) if self._execute_horizon is None else self._execute_horizon
        if horizon > len(decoded_steps):
            raise ValueError(
                f"execute_horizon={horizon} exceeds the model's action_horizon={len(decoded_steps)}"
            )
        return [self._wrap_action_step(step) for step in decoded_steps[:horizon]]

    def _serialize_diagnostics(self, encoded: dict[str, Any], diagnostics: Any) -> dict[str, Any]:
        """Build a msgpack-compatible payload for the simulator-side live-timeline join."""
        return {
            "prompt": encoded["prompt"],
            "canonical_observation_video": np.asarray(encoded["observation_video"], dtype=np.float32),
            "canonical_state": np.asarray(encoded["state"], dtype=np.float32),
            "selected_actions": np.asarray(diagnostics.selected_actions, dtype=np.float32),
            "candidate_actions": np.asarray(diagnostics.candidate_actions, dtype=np.float32),
            "model_candidate_actions": np.asarray(diagnostics.model_candidate_actions, dtype=np.float32),
            "selected_index": int(diagnostics.selected_index),
            "q_values": None if diagnostics.q_values is None else np.asarray(diagnostics.q_values, dtype=np.float32),
            # msgpack-numpy has no bfloat16 encoding. The selected latent is retained losslessly
            # enough for diagnostics by promoting it to float32 before crossing the process boundary.
            "future_video_latents": (
                None
                if diagnostics.future_video_latents is None
                else np.asarray(diagnostics.future_video_latents, dtype=np.float32)
            ),
            "future_video": None if diagnostics.future_video is None else np.asarray(diagnostics.future_video),
            "policy_timing": {str(key): float(value) for key, value in diagnostics.policy_timing.items()},
        }

    def get_diagnostics(self) -> dict[str, Any] | None:
        """Return diagnostics for the most recent single-environment action RPC."""
        if not self._diagnostics_enabled:
            return None
        if None not in self._latest_diagnostics_by_env:
            raise RuntimeError("get_diagnostics() called before get_action() produced diagnostics")
        return self._latest_diagnostics_by_env[None]

    def get_diagnostics_batch(self, env_idx_list) -> list[dict[str, Any]] | None:
        """Return one diagnostic payload per environment in the action RPC's exact order."""
        if not self._diagnostics_enabled:
            return None
        coerced_env_idx_list = [int(env_idx) for env_idx in env_idx_list]
        missing = [env_idx for env_idx in coerced_env_idx_list if env_idx not in self._latest_diagnostics_by_env]
        if missing:
            raise RuntimeError(
                f"get_diagnostics_batch() has no diagnostics for env indices {missing}; "
                "call get_action_batch() first with the same ordered environment list"
            )
        return [self._latest_diagnostics_by_env[env_idx] for env_idx in coerced_env_idx_list]

    def get_diagnostic_settings(self) -> dict[str, Any]:
        """Expose bounded logging controls to the simulator process through the existing RPC."""
        return {
            "enabled": self._diagnostics_enabled,
            "flow_config_name": str(self.model_cfg["flow_train_config"]),
            "flow_checkpoint": str(self.model_cfg["flow_checkpoint_dir"]),
            "value_config_name": self.model_cfg.get("value_train_config"),
            "value_checkpoint": self.model_cfg.get("value_checkpoint_dir"),
            "category_id": str(self.model_cfg.get("diagnostics_category_id", "native")),
            "discount": float(self.model_cfg.get("diagnostics_discount", 0.998)),
            "future_frame_step_interval": int(
                self.model_cfg.get("diagnostics_future_frame_step_interval", 5)
            ),
            "video_fps": int(self.model_cfg.get("diagnostics_video_fps", 5)),
            "wandb_enabled": bool(self.model_cfg.get("diagnostics_wandb_enabled", False)),
            "wandb_project": str(self.model_cfg.get("diagnostics_wandb_project", "robodojo-rollout-eval")),
            "wandb_run_name": self.model_cfg.get("diagnostics_wandb_run_name"),
        }

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        """Store one observation per environment for the next `get_action_batch` call.

        Every element of `obs_list` must carry its own `"env_idx"` (the harness always attaches
        one -- see `src/eval_client/eval_env.py`'s `get_obs_batch`); a missing key raises
        `KeyError` naming the offending position rather than defaulting to the list position (a
        fallback would silently mis-key per-env codec/observation state on a reordered or
        sparse batch).

        The first call after `reset()` builds one fresh `RoboDojoEvalCodec` per environment index
        (constructed identically to the single-env `self._codec`). Every later call within the
        same round must use an env-index set that is a subset of the previous call's -- a batched
        round's running-env set only ever shrinks (see `deploy.py`'s `eval_one_episode_batch`), so
        a new or reappearing index would mean either a bug in the driver or an environment that
        finished and restarted mid-episode; either way, silently building it a fresh codec would
        restart quaternion sign-canonicalization for that environment without anyone noticing.
        """
        if not obs_list:
            raise ValueError("update_obs_batch() requires a non-empty obs_list")

        env_idx_list: list[int] = []
        for position, obs in enumerate(obs_list):
            if "env_idx" not in obs:
                raise KeyError(f"obs_list[{position}] is missing 'env_idx'; available keys: {sorted(obs)}")
            env_idx_list.append(int(obs["env_idx"]))
        if len(set(env_idx_list)) != len(env_idx_list):
            raise ValueError(f"update_obs_batch() received duplicate env indices: {env_idx_list}")

        previous_env_idx_list = self._batch_env_idx_list
        if previous_env_idx_list is None:
            self._batch_codecs = {
                # Same composite_height/composite_width derived once from flow_train_config in
                # __init__ (see the comment there) -- constructed identically to self._codec.
                env_idx: _codec.RoboDojoEvalCodec(
                    _codec.RoboDojoEvalCodecConfig(
                        gripper_key=_GRIPPER_KEY,
                        action_space=self._codec_action_space,
                        composite_height=self._composite_height,
                        composite_width=self._composite_width,
                    )
                )
                for env_idx in env_idx_list
            }
        else:
            previous_env_idx_set = set(previous_env_idx_list)
            new_or_reappearing = [env_idx for env_idx in env_idx_list if env_idx not in previous_env_idx_set]
            if new_or_reappearing:
                raise ValueError(
                    f"update_obs_batch() received env indices {new_or_reappearing} absent from the "
                    f"previous call's env set {sorted(previous_env_idx_set)}; a batched round's env "
                    "set may only shrink within a round (see this method's docstring)."
                )

        self._batch_env_idx_list = env_idx_list
        self._batch_observations = dict(zip(env_idx_list, obs_list, strict=True))

    def get_action_batch(self, env_idx_list) -> list[list[dict[str, Any]]]:
        """Run one inference call per environment in `env_idx_list`, in order.

        `env_idx_list` is the server's sole positional argument for this RPC (`deploy.py` calls
        `model_client.call(func_name="get_action_batch", obs=env_idx_list)`, and
        `model_server.py`'s generic dispatch invokes `method(obs)` positionally). It must equal
        the env-index list from the last `update_obs_batch` call, as an ORDERED sequence -- no
        padding, skipping, or reordering -- since the driver indexes every environment's returned
        chunk by that same order (`eval_one_episode_batch`'s `env_actions[action_idx]`).

        `self._episode_call_index` and `self._global_call_index` each advance exactly ONCE per
        call to this method, not once per environment: from the driver's perspective a batched
        call is a single inference round-trip, so every environment's q-log line for this call
        shares one `global_call_index`/`episode_call_index` pair and is disambiguated from its
        batch-mates by `env_idx` alone (see `_format_q_value_log_entry`'s docstring).
        """
        if self._batch_codecs is None or self._batch_observations is None or self._batch_env_idx_list is None:
            raise RuntimeError(
                "get_action_batch() called before update_obs_batch() (since the last reset()); "
                "no observations to act on"
            )

        coerced_env_idx_list = [int(env_idx) for env_idx in env_idx_list]
        if coerced_env_idx_list != self._batch_env_idx_list:
            raise ValueError(
                f"get_action_batch(env_idx_list={coerced_env_idx_list}) does not match the ordered "
                f"env indices from the last update_obs_batch() call ({self._batch_env_idx_list}); "
                "no padding, skipping, or reordering is supported."
            )

        batch_codecs = self._batch_codecs
        batch_observations = self._batch_observations
        per_env_action_steps = [
            self._infer_action_steps(
                batch_codecs[env_idx],
                batch_observations[env_idx],
                env_idx=env_idx,
            )
            for env_idx in coerced_env_idx_list
        ]

        chunk_lengths = {len(action_steps) for action_steps in per_env_action_steps}
        if len(chunk_lengths) > 1:
            raise ValueError(
                f"get_action_batch produced mismatched per-env chunk lengths "
                f"{[len(action_steps) for action_steps in per_env_action_steps]} for "
                f"env_idx_list={coerced_env_idx_list}; the driver indexes every environment's "
                "chunk in lockstep (deploy.py's eval_one_episode_batch), so every environment "
                "must return the same chunk length."
            )

        self._episode_call_index += 1
        self._global_call_index += 1
        return per_env_action_steps

    def reset(self) -> None:
        """Reset per-episode state at the start of every eval round.

        Within one batched round, every environment's inference draws from this single
        `BestOfNMotPolicy` instance and therefore one shared rng stream (`self._policy._rng`) --
        deliberately not one stream per environment. `BestOfNMotPolicy.reset()` restores that
        stream to its construction-time seed, and `infer()` splits a fresh sub-key off it on
        every call (flow noise, value-scoring rng, and best-of-N selection rng); consecutive
        calls always draw independent candidates whether they are successive calls for the same
        environment or calls for different environments within the same round, so sharing one
        stream costs nothing statistically and avoids tracking `bon_num_samples`-worth of
        per-environment rng state.
        """
        self._codec.reset()
        self._policy.reset()
        self._latest_obs = None
        self._batch_codecs = None
        self._batch_observations = None
        self._batch_env_idx_list = None
        self._latest_diagnostics_by_env = {}
        self._episode_index += 1
        self._episode_call_index = 0

    def _wrap_action_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Match the live protocol's array-valued action fields.

        `RoboDojoEvalCodec.decode_action_chunk` returns the gripper value as a bare Python float
        (its own docstring: `"{prefix}gripper_state" (a Python float)`), but
        `src/eval_client/eval_env.py`'s `validate_action_dict` requires every action-dict value to be
        1-D array-like (`np.asarray(value).ndim == 1`) matching `ee_dim` (1 for `arx_x5`) — a bare
        float has `ndim == 0` and would be rejected. The 7-D `ee_pose` values are already arrays and
        pass through unchanged.
        """
        wrapped: dict[str, Any] = {}
        for key, value in step.items():
            if key.endswith(_GRIPPER_KEY):
                wrapped[key] = np.asarray([value], dtype=np.float32)
            else:
                wrapped[key] = np.asarray(value, dtype=np.float32)
        return wrapped
