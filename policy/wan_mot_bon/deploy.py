"""Native RoboDojo execution loops for the Wan MoT Best-of-N adapter."""

from pathlib import Path

from openpi.evaluation import robodojo_native_bridge as _native_diagnostics


def _create_diagnostic_session(task_environment, model_client):
    settings = _native_diagnostics.NativeDiagnosticsSettings.from_payload(
        model_client.call(func_name="get_diagnostic_settings")
    )
    if not settings.enabled:
        return None
    return _native_diagnostics.NativeDiagnosticsSession(
        Path(task_environment.save_dir) / "diagnostics",
        task_id=task_environment.task_name,
        display_name=task_environment.task_name.replace("_", " ").title(),
        run_id=task_environment.run_id,
        policy_seed=int(task_environment.eval_seed),
        settings=settings,
    )


def _record_step(session, task_environment, env_idx, observation, rewards):
    if session is None:
        return
    terminated, truncated, success, _ = _native_diagnostics.terminal_state(task_environment, env_idx)
    session.record_step(
        env_idx,
        observation,
        reward=rewards[env_idx],
        terminated=terminated,
        truncated=truncated,
        success=success,
    )


def _finish_diagnostics(session, task_environment, env_idx_list):
    if session is None:
        return
    final_success_by_env = {}
    termination_reason_by_env = {}
    for env_idx in env_idx_list:
        _, _, success, reason = _native_diagnostics.terminal_state(task_environment, env_idx)
        final_success_by_env[env_idx] = success
        termination_reason_by_env[env_idx] = reason
    session.finish(
        final_success_by_env=final_success_by_env,
        termination_reason_by_env=termination_reason_by_env,
    )


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    diagnostics_session = _create_diagnostic_session(TASK_ENV, model_client)
    diagnostic_env_indices = []
    cached_observation = None

    while not TASK_ENV.is_episode_end():
        observation = TASK_ENV.get_obs() if cached_observation is None else cached_observation
        cached_observation = None
        model_client.call(func_name="update_obs", obs=observation)
        actions = model_client.call(func_name="get_action")
        if diagnostics_session is not None:
            diagnostics = model_client.call(func_name="get_diagnostics")
            diagnostics_session.start_replan(
                0,
                observation,
                diagnostics,
                environment_seed=int(TASK_ENV.current_env_seed_map[0]),
            )
            diagnostic_env_indices = [0]

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if diagnostics_session is not None:
                cached_observation = TASK_ENV.get_obs()
                rewards = _native_diagnostics.step_rewards(TASK_ENV)
                _record_step(diagnostics_session, TASK_ENV, 0, cached_observation, rewards)

            episode_ended = TASK_ENV.is_episode_end()
            if episode_ended or action_idx + 1 == len(actions):
                break
            if diagnostics_session is None:
                TASK_ENV.get_obs()

        if diagnostics_session is not None:
            diagnostics_session.close_replan(0)

    _finish_diagnostics(diagnostics_session, TASK_ENV, diagnostic_env_indices)


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    diagnostics_session = _create_diagnostic_session(TASK_ENV, model_client)
    diagnostic_env_indices = set()
    cached_observations = {}

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if all(env_idx in cached_observations for env_idx in env_idx_list):
            obs_list = [cached_observations.pop(env_idx) for env_idx in env_idx_list]
        else:
            obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
        if diagnostics_session is not None:
            diagnostics_list = model_client.call(func_name="get_diagnostics_batch", obs=env_idx_list)
            for env_idx, observation, diagnostics in zip(env_idx_list, obs_list, diagnostics_list, strict=True):
                diagnostics_session.start_replan(
                    env_idx,
                    observation,
                    diagnostics,
                    environment_seed=int(TASK_ENV.current_env_seed_map[env_idx]),
                )
                diagnostic_env_indices.add(env_idx)

        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)
            if diagnostics_session is not None:
                step_obs_list = TASK_ENV.get_obs_batch(env_idx_list)
                for env_idx, observation in zip(env_idx_list, step_obs_list, strict=True):
                    cached_observations[env_idx] = observation
                rewards = _native_diagnostics.step_rewards(TASK_ENV)
                for env_idx, observation in zip(env_idx_list, step_obs_list, strict=True):
                    _record_step(diagnostics_session, TASK_ENV, env_idx, observation, rewards)

            episode_ended = TASK_ENV.is_episode_end()
            if episode_ended or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [index for index, env_idx in enumerate(env_idx_list) if env_idx in running]
            actions = [actions[index] for index in active_batch_idx]
            env_idx_list = [env_idx_list[index] for index in active_batch_idx]
            if diagnostics_session is None:
                TASK_ENV.get_obs_batch(env_idx_list)

        if diagnostics_session is not None:
            for env_idx in env_idx_list:
                diagnostics_session.close_replan(env_idx)

    _finish_diagnostics(diagnostics_session, TASK_ENV, sorted(diagnostic_env_indices))
