"""Single-stroke fruit peeling with a kinematic knife."""

from importlib.util import find_spec

# Offline fruit reports also import this package on hosts without Gymnasium or CUDA.
if find_spec("gymnasium") is not None:
    from gymnasium.envs.registration import register

    register(
        id="FruitPeeling-v0",
        entry_point="peeling_env.env:PeelingEnv",
        nondeterministic=True,
    )
