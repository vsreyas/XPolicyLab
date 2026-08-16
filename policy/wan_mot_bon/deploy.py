def eval_one_episode(TASK_ENV, model_client):

    model_client.call(func_name="reset") # reset policy

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        obs = TASK_ENV.get_obs() # Get Observation
        model_client.call(func_name="update_obs", obs=obs)  # Update Observation
        actions = model_client.call(func_name="get_action") # Get Action according to observation chunk

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            # get_obs() still runs every step -- it drives video streaming and end-frame capture
            # inside the harness (eval_env.py's get_obs_batch) regardless of who consumes the
            # observation -- but the model only ever reads the single most recent update_obs()
            # call, which this loop's next top-of-while fetch will overwrite before get_action()
            # runs again. Shipping every intermediate frame over the wire is therefore pure
            # overhead: fetch it for the side effect, but don't send it.
            TASK_ENV.get_obs()

def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        env_idx_list = TASK_ENV.get_running_env_idx_list() # Get Running Environment Index List
        obs_list = TASK_ENV.get_obs_batch(env_idx_list) # Get Observation
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)  # Get Action according to observation chunk

        chunk_size = len(actions[0]) # Get the chunk size
        for action_idx in range(chunk_size): # Iterate over the action chunk
            current_action_list = [env_actions[action_idx] for env_actions in actions] # Get the current action list
            TASK_ENV.take_action_batch(current_action_list, env_idx_list) # Take the action

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size: # Check whether the episode ends
                break

            running = set(TASK_ENV.get_running_env_idx_list()) # Get the running environment index list
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running] # Get the active batch index

            actions = [actions[i] for i in active_batch_idx] # Get the active action list
            env_idx_list = [env_idx_list[i] for i in active_batch_idx] # Get the active environment index list
            # get_obs_batch() still runs every step for the same reason as the single-env loop
            # above (video streaming / end-frame capture), but the model only ever reads the
            # observations from the single most recent update_obs_batch() call, which the next
            # top-of-while fetch overwrites before get_action_batch() runs again. Shipping E envs
            # x 3 cameras over the wire every intermediate step -- the largest linear-in-E cost in
            # this loop -- is therefore pure overhead: fetch for the side effect, don't send it.
            TASK_ENV.get_obs_batch(env_idx_list)
