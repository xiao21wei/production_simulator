from gym.envs.registration import register

# Registrar for the gym environment
# https://www.gymlibrary.ml/content/environment_creation/ for reference
register(
    disable_env_checker=True,
    order_enforce=False,
    id='fjsp-v0',  # Environment name (including version number)
    entry_point='env.fjsp_env:FJSPEnv',  # The location of the environment class, like 'foldername.filename:classname'
)

# LNSRepairEnv is used directly (not via gym.make); register when a Gym wrapper exists.