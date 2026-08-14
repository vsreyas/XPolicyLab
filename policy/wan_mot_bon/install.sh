#!/bin/bash
set -euo pipefail

# No-op by design: unlike every other adapter, wan_mot_bon's policy code and all its dependencies
# live in batch_value_learning's own uv-managed venv (/home/sreyasv/Projects/batch_value_learning/
# .venv), not in a conda env this script would create/populate. That venv is expected to already
# exist (`uv sync` inside batch_value_learning) and is never modified by this repo's tooling.
#
# HARD STOP as shipped: the batch_value_learning venv is currently MISSING `msgpack_numpy`
# (PyPI/uv package name `msgpack-numpy`), imported at module level by
# client_server/ws/protocol/codec.py. setup_policy_server.py's ws branch cannot construct a
# PolicyServer without it, so the server process will not start -- this is not a soft warning.
# This script deliberately does not install it: installing into that venv is out of scope for this
# adapter's tooling. From the batch_value_learning checkout: `uv add msgpack-numpy && uv sync`.
#
# Everything else setup_policy_server.py's websocket path imports (websockets, msgpack, pydantic,
# numpy, opencv-python, pyyaml) was confirmed importable from that venv's python at the time this
# adapter was built.
echo "[INSTALL] wan_mot_bon has nothing to install: it runs entirely inside the existing"
echo "[INSTALL] batch_value_learning venv (/home/sreyasv/Projects/batch_value_learning/.venv)."
echo "[INSTALL] HARD STOP as shipped: msgpack_numpy is missing from that venv and the policy"
echo "[INSTALL] server cannot start without it. Install it there first: 'uv add msgpack-numpy"
echo "[INSTALL] && uv sync' from the batch_value_learning checkout."
