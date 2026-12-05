"""
    All study settings in one place, with default hyperparameters for report experimentation
"""

# We store everything in a single dict so we can have an easy way to modify them 
parameters = {
    "lidar_counts": (5, 12, 25, 100),
    "gaps": (100, 150, 200),
    "focal_setting": ("lidar25", 150),
    "controllers": 16,  # 16 candidate controllers per epoch
    "epochs": 32, # 32 update rounds after an initial population (budget = 528)
    "seed": 3, # group number :) 
    "layouts": 2, # fixed training pipe layouts, averaged per evaluation
    "runs": 10, # independent paired runs per (observation, gap, algorithm)
    "held_out_layouts": 8, # unseen layouts run on each run's winning controller
    "frames": 1040, # episode frame cap (surviving the entire experiment is 128.30, keeping it large enough)
    "workers": 4, # worker processes for multiprocessing
    "targets": (5.0, 10.0, 20.0, 50.0),  # fixed reward targets for ECDF and ERT
    "hill_step_length": 0.75, # RSHC local step length before clipping
    "de": {
        "differential_weight": 0.6, 
        "crossover": 0.8,
        "mutation_base": "rand"
    }, # DE Hyperparams
    "pso": {
        "inertia": 0.7,
        "cognitive": 1.4, 
        "social": 1.4, 
        "speed_limit": 0.3, 
        "topology": "global"
    } # PSO Hyperparams
}

# expose all observations and total evaluation budget 
parameters["observations"] = ("features", *(f"lidar{n}" for n in parameters["lidar_counts"]),
                              )
parameters["budget"] = parameters["controllers"] * (1 + parameters["epochs"])