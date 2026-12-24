from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def microduck_ppo_runner_cfg(experiment_name="microduck_velocity_phase"):
    return RslRlOnPolicyRunnerCfg(
        experiment_name=experiment_name,
        logger="tensorboard",
        actor=RslRlModelCfg(
            hidden_dims=(256, 128, 64), obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution",
                              "init_std": 0.5, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(),
        num_steps_per_env=24,
        save_interval=50,
        max_iterations=3000,
    )
