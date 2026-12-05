"""
    Flappy Bird controller wrapper and study problem builder
"""

import gymnasium as gym
import flappy_bird_gymnasium 
import numpy as np 

# The Flappy Bird controller 
class GymProblem: 
    def __init__(
            self, 
            env_name="FlappyBird-v0",
            use_lidar=True,
            n_lidar=12,
            pipe_gap=100,
            *,
            frames=None
    ):
        self.env_name = env_name 
        self.pipe_gap = pipe_gap 
        self.use_lidar = use_lidar 
        self.n_lidar = n_lidar 
        self.frames = frames 
        self.env = self._make_env(None) 

        original_state_size = self.env.observation_space.shape[0]
        if self.use_lidar: 
            self.lidar_indices = np.linspace(
                0, original_state_size - 1, self.n_lidar, dtype=int
            ) # Evenly spaced rays across 180-ray view 
            self.state_size = self.n_lidar
        else: 
            self.lidar_indices = None 
            self.state_size = original_state_size 

        self.n_outputs = int(self.env.action_space.n) # 0 glide, 1 flap
        self.n_variables = self.state_size * self.n_outputs 
        self.M = np.zeros((self.state_size, self.n_outputs))

    def _make_env(self, render_mode):
        return gym.make(
            self.env_name, 
            use_lidar = self.use_lidar, 
            pipe_gap = self.pipe_gap, 
            render_mode=render_mode,
            max_episode_steps=self.frames, 
            disable_env_checker=True
        )

    def process_observation(self, observation):
        if self.use_lidar: 
            return observation[self.lidar_indices]
        return observation 

    # draw a random controller sample in [-1, 1]^d
    def sample(self): 
        return np.random.uniform(-1, 1, size=self.n_variables)

    # Play one episode with fixed weights, returning total reward or full metrics
    def play_episode(self, x, render_mode=None, *, seed=None, return_details=False):
        self.M = np.asarray(x).reshape(self.state_size, self.n_outputs)
        env = self.env if render_mode is None else self._make_env(render_mode) 

        try: 
            observation, _ = env.reset(seed=seed) 
            observation = self.process_observation(observation)
            steps = 0 
            total_reward = 0.0 

            while True: 
                # linear controller without bias 
                action = int(np.argmax(self.M.T @ observation)) 
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward 
                steps += 1
                observation = self.process_observation(observation) 

                if terminated or truncated: 
                    break 
        finally: 
            if render_mode is not None: 
                env.close() 
        
        if return_details: 
            return dict(
                seed=seed, 
                reward=total_reward, 
                pipes=int(info["score"]),
                steps=steps,
                capped=truncated and not terminated
            )

        return total_reward 

    def __call__(self, x):
        return self.play_episode(x) 

    def show(self, x, *, seed=None):
        return self.play_episode(x, "human", seed=seed)

def for_study(observation, gap, frames):
    """
        Convert a study label into configured GymProblem
    """
    if observation == "features": 
        return GymProblem(use_lidar=False, pipe_gap=gap, frames=frames)

    count = observation.removeprefix("lidar") 
    if count == observation or not count.isdigit() or not 1 <= int(count) <= 180: 
        raise ValueError("use features or lidarN with N in between 1 and 180")
    
    return GymProblem(use_lidar=True, n_lidar=int(count), pipe_gap=gap, frames=frames)

if __name__ == "__main__":
    problem = GymProblem(use_lidar=True, n_lidar=10, pipe_gap=100)
    try:
        x = problem.sample() 
        print("Fitness: ", problem(x))
        print("Fitness: ", problem.show(x)) 
    finally: 
        problem.env.close() 
