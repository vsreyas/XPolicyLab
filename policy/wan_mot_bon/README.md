# wan_mot_bon

**Contributor:** RoboDojo Team | **Paper:** Not applicable — internal batch_value_learning adapter | **arXiv:** Not applicable | **Original code:** `batch_value_learning` (`src/openpi/policies/best_of_n_mot_policy.py`, `src/openpi/policies/robodojo_eval_codec.py`)

`wan_mot_bon` serves batch_value_learning's best-of-N Wan MoT (mixture-of-transformers) policy to RoboDojo: a flow-matching action expert samples `bon_num_samples` candidate 40-step action chunks from the current observation, an optional value expert scores them, and the best chunk (or the sole candidate, in BC-only mode) is returned. `model.py` is a thin composition of two already-built batch_value_learning components — it holds no modeling logic itself; see their own docstrings for the loading/inference contract. There is no adapter-side prompt-embedding lookup: `BestOfNMotPolicy`'s own input transforms already run one over `text_embeddings_dirs` (see the config table below).

**Eval-only submission**: `process_data.sh` / `train.sh` are intentionally absent. Data conversion and training for this checkpoint family live entirely in `batch_value_learning` (`scripts/train_value_function.py`, `scripts/train.py`, `src/openpi/training/config.py`'s `wan_robodojo_mot_*` configs), not in this repo.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Unlike every other adapter here, `wan_mot_bon` does not install into (or need) a policy conda env: the policy server always execs `batch_value_learning`'s own uv-managed venv python directly (`/home/sreyasv/Projects/batch_value_learning/.venv/bin/python`), in-process. `install.sh` is a documentation-only no-op — see it for the one dependency that venv is missing, `msgpack_numpy` (imported at module level by `client_server/ws/protocol/codec.py`). This is no longer a hard stop: it is vendored, `--no-deps`, at `_vendor/msgpack_numpy.py` (no bundled numpy copy to shadow the venv's own), and `setup_eval_policy_server.sh` appends `_vendor/` to `PYTHONPATH` — last, so it only fills this one gap and never shadows a real venv package. Do not add anything else to `_vendor/`, and do not reinstall `msgpack_numpy` with deps. The durable fix — adding `msgpack-numpy` as a real `batch_value_learning` dependency (`uv add msgpack-numpy` in that project's own `pyproject.toml`) — is pending a user decision, since that repo is outside this adapter's write scope.

```bash
cd XPolicyLab/policy/wan_mot_bon
bash install.sh   # prints the missing-dependency note; nothing to run otherwise
```

The env-client side (RoboDojo/Isaac Sim) uses a normal RoboDojo conda env, same as every other adapter.

## Data Processing / Training

Not supported from this repo — see "Eval-only submission" above.

## Evaluation

```bash
cd XPolicyLab/policy/wan_mot_bon
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_placeholder> <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_bowls wan_mot_bon arx_x5 ee 0 0 0 unused <eval_env_conda_env>
```

`action_type` must be `ee` — this adapter's codec only encodes/decodes end-effector pose + gripper actions (the 16-D `[left_pose(7), left_gripper(1), right_pose(7), right_gripper(1)]` "quat16" layout the MoT model was trained on); `Model.__init__` raises if any other value is passed. It targets `env_cfg_type=arx_x5` (the `dual_x5` robot: 2 arms, 1-D gripper each) specifically — action dimensions are fixed by the trained model's action space rather than looked up from `get_robot_action_dim_info(env_cfg_type)` (see "Deviations" below).

Argument 9 (`policy_env_placeholder`) is accepted only to keep the standard 10-positional-arg `eval.sh` contract byte-compatible with every other adapter; `setup_eval_policy_server.sh` ignores it and always execs the batch_value_learning venv.

`EVAL_ENV_TYPE=debug` runs the offline wiring check (no simulator); leave it unset or set `EVAL_ENV_TYPE=sim` for RoboDojo simulation. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

### Live value/future diagnostics

`deploy_diagnostics.yml` is a ready-to-run smoke profile for the completed IDM checkpoint at step
199999 and dataset-t0 value checkpoint at step 155000. Select it with
`WAN_MOT_BON_DEPLOY_CONFIG=deploy_diagnostics.yml`. The native deploy loop records the candidate
actions, q-values, selection, predicted future, exact post-action simulator frames/rewards, and
terminal state under the timestamped RoboDojo result directory:

```text
eval_result/RoboDojo/.../<timestamp>/
├── _result.json
└── diagnostics/
    ├── aggregate_results.json
    └── robodojo_rollout/<category>/<task>/<rollout-id>/
        ├── summary.json, q_return_trace.json, action_trace.json
        ├── replan_*_raw.npz
        ├── environment_rollout.mp4
        └── future_comparisons.mp4
```

The ordinary `deploy.yml` keeps diagnostics disabled. Enabling diagnostics does not change the
action payload; it retrieves the diagnostic payload with separate WebSocket RPCs after inference.

`deploy_diagnostics_xemb.yml` evaluates the committed cross-embodiment-warm-started pair (flow-BC
step 27000 and observation-only value step 30000). This lineage has no dataset-t0/IDM arm because
its source future spacing does not align exactly with RoboDojo's 25 fps grid. Diagnostic runs still
sample and decode its frozen video backbone on an independent RNG stream; those latents are logged
but never enter the action or value expert's KV cache, so enabling diagnostics cannot condition or
otherwise change policy selection.

## Configuration (`deploy.yml`)

Beyond the standard key set (see [CONTRIBUTING.md](../../CONTRIBUTING.md)), this adapter adds:

| Key | Default | Meaning |
| --- | --- | --- |
| `flow_train_config` | `wan_robodojo_mot_flow_bc` | Registered openpi config name for the flow-BC action expert (`predict_actions=True`, `expert_video_conditioning="none"`). |
| `flow_checkpoint_dir` | `null` | Checkpoint directory for the flow expert. **Required** — `Model.__init__` raises a clear error if left unset. |
| `value_train_config` | `null` | Registered openpi config name for the value expert. Must be set together with `value_checkpoint_dir` (both or neither) — `Model.__init__` raises if exactly one is set. |
| `value_checkpoint_dir` | `null` | Checkpoint directory for the value expert. Leave both value keys `null` for BC-only mode (`bon_num_samples` must then be `1`). |
| `codec_action_space` | `native_16d` | Selects `RoboDojoEvalCodecConfig.action_space`. `native_16d` matches the `_rdvid`/plain (non-mapped) config family above. `unified_20d` is for configs that set `unified_state_mapping`/`unified_action_space_mapping` (e.g. the `_mixed_action_3s` families) — the codec forward-maps state into the unified xyzw convention and inverts a 20-D unified action chunk back to the live per-arm dicts. `Model.__init__` raises on any other value. |
| `bon_num_samples` | `1` | Number of action chunks sampled per inference call. `> 1` requires both value keys set. |
| `bon_selection` | `argmax` | `argmax` or `softmax` over the per-candidate value estimates. |
| `bon_softmax_temperature` | `1.0` | Temperature for `softmax` selection; unused for `argmax`. |
| `text_embeddings_dirs` | `[wan22_text_embeddings_seq64, wan22_text_embeddings_seq64_eval_tasks]` (both under `/home/sreyasv/data/RoboDojo/`) | **Full replacement** (not additive) for the flow config's own prompt-embedding lookup directories, forwarded to `BestOfNMotPolicy.from_checkpoints(text_embeddings_dirs=...)`. The flow config's own registered store is not searched unless it is also listed here — both stores are listed by default so training-store prompts keep resolving alongside the 5 held-out eval-task prompts. Later entries override earlier ones on prompt collision. A prompt missing from every configured store raises at inference time (fail-fast; no silent fallback). |
| `execute_horizon` | `null` | How many steps of the sampled 40-step action chunk `get_action()` returns (the replan cadence). `null` returns the full chunk — one inference call per 40 env steps. **This default is a starting point, not a tuned value** — a shorter `execute_horizon` replans more often (fresher observations, more inference calls); revisit once real eval numbers exist. |

The standard `seed` key (already in the base key set) also seeds `BestOfNMotPolicy`'s internal sampling rng — no separate key for this.

## Notes

- **Batch eval (parallel Isaac Sim environments).** `eval_batch: true` is the shipped default: `Model` implements `update_obs_batch`/`get_action_batch` alongside the single-env `update_obs`/`get_action`. The number of parallel environments `E` is not a `deploy.yml` key — it comes from the harness's own `--num_envs` / `env_cfg/sim/sim_config.yml`'s `scene.num_envs`, auto-capped for `*_random` tasks by `sim.scene.clutter_env_limit` (`utils/pipeline_utils.py`'s `resolve_random_task_num_envs`, default 5). `Model` keeps one `RoboDojoEvalCodec` per environment (keyed by the harness's own `"env_idx"` on each observation), so each environment's quaternion sign-canonicalization and last-seen-instruction state stay independent; `BestOfNMotPolicy` itself is shared across every environment in a round (see `Model.reset`'s docstring for why that is statistically sound). Both batch methods fail fast rather than silently coping: `update_obs_batch` raises `KeyError` on a missing `"env_idx"`, `ValueError` on duplicate indices, and `ValueError` if a later call in the same round introduces an index outside the previous call's set (a round's running-env set may only shrink); `get_action_batch` raises `RuntimeError` if called before any `update_obs_batch`, and `ValueError` if its `env_idx_list` argument does not exactly equal — as an ordered sequence — the indices from the last `update_obs_batch` call. `bon_q_log_path` entries (and the stdout summary line) carry an `"env_idx"` field under batch eval; because the harness calls `reset()` twice per round (see `Model.reset`), an episode is properly identified by the pair `(reset-round, env_idx)`, not by the log's `episode_index` alone. Note that setting `eval_batch: true` makes `eval_one_episode_batch` the only path `run_eval()` takes (`src/eval_client/eval_env.py`'s `run_eval`), even for a single-environment (`E=1`) run — the single-env `update_obs`/`get_action` path stays in `Model` and is exercised by `_smoke_test.py`, but a real `bash eval.sh` run no longer reaches it. **Policy-side GPU memory does not scale with `E`** under this design — the resident flow/value models and the per-inference batch shape (`bon_num_samples` candidates for one environment's observation) are unchanged by how many environments call `get_action_batch` in a round, since each environment is scored by its own sequential `BestOfNMotPolicy.infer()` call, not a wider batch. `WAN_MOT_BON_XLA_MEM_FRACTION` sizing (see the GPU memory note below) is therefore unaffected by `E`; only Isaac Sim's own per-environment memory use scales with it.
- **Gripper key.** `RoboDojoEvalCodec`'s own default `gripper_key` (`"gripper_state"`) does not match the live protocol; `model.py` overrides it to `"ee_joint_state"` (confirmed against `env/observation_manager/obs_manager.py` and `src/eval_client/eval_env.py`'s `validate_action_dict` in the RoboDojo repo, and cross-checked against `policy/H_RDT/model.py`'s use of the same convention via `unpack_robot_state`).
- **Quaternion normalization.** The codec does not renormalize predicted quaternions to unit length, and this adapter does not add that itself. The RoboDojo env's action-consumption path (`utils/transformer.py`'s `pose_to_matrix` via `scipy.spatial.transform.Rotation.from_quat`, and `env/planner_manager/curobo_planner.py`'s `_trans_from_world_to_base` via `transforms3d.quaternions.quat2mat`/`mat2quat`) normalizes internally regardless of input scale — verified empirically (see this adapter's build report) — so no renormalization is needed on the wire.
- **Action dimensions are hard-coded**, not derived from `get_robot_action_dim_info(env_cfg_type)`: the trained MoT model always emits the fixed 16-D dual-arm quat16 layout, independent of `env_cfg_type`. This is a deliberate scope limitation for a single-robot-family adapter, not an oversight — flagged here per `CONTRIBUTING.md`'s dimension-lookup convention.
- **GPU memory sizing is unverified for `bon_num_samples > 1`.** `setup_eval_policy_server.sh` sets `XLA_PYTHON_CLIENT_MEM_FRACTION` to `0.35` by default (sized for BC-only: one resident fp32 flow model, sharing the box's single GPU with Isaac Sim), overridable via the `WAN_MOT_BON_XLA_MEM_FRACTION` environment variable. Best-of-N mode keeps a *second* resident fp32 model (the value expert), which likely exceeds `0.35` of this box's GPU. Run a sizing pass (raise `WAN_MOT_BON_XLA_MEM_FRACTION` as needed, watching for OOM against Isaac Sim's own usage) before trusting the default for the first `bon_num_samples > 1` launch.
- **Gripper units confirmed.** The live wire's gripper value is a `[0, 1]`-normalized opening fraction (`env/observation_manager/obs_manager.py` normalizes it into `[0, 1]` before writing `state`; `src/eval_client/eval_env.py`'s `take_action_batch` does `np.clip(val, 0, 1)` then rescales by `robot.gripper_scale` — both in the RoboDojo repo). This adapter passes that `[0, 1]` value straight into `state[7]`/`state[15]` and back out unchanged. The training-data convention was independently confirmed to match: the training norm stats show dims 7 and 15 of the 16-D layout span exactly `[0, 1]`, so no unit mismatch.
