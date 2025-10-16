# Team SquiRL HalfCheetah

This coursework implements and compares various reinforcement learning algorithms for continuous control tasks, specifically using the HalfCheetah environment from Gymnasium.

## Overview

The project features implementations of four popular RL algorithms that we have chosen to solve the HalfCheetah environment:

- Deep Deterministic Policy Gradient (DDPG)
- Twin Delayed Deep Deterministic Policy Gradient (TD3)
- Soft Actor-Critic (SAC)
- Truncated Quantile Critics (TQC)

## Project Structure

- `src/`: Source code directory
  - `DDPG.py`: Implementation of Deep Deterministic Policy Gradient
  - `TD3.py`: Implementation of Twin Delayed DDPG
  - `SAC.py`: Implementation of Soft Actor Critic
  - `TQC.py`: Implementation of Truncated Quantile Critics
  - `replay_buffer.py`: Experience replay buffer implementation
  - `utils.py`: Utility functions for visualization and recording
  - `train.py`: Training script for all algorithms
- `evaluate_agent.py`: Evaluation script to assess trained agents
- `src/checkpoints/`: Directory for saving trained models. (This is currently empty and will exist after running training command given below)
- `evaluation_results/`: Directory for evaluation outputs. (This is currently empty and will exist after running evaluation command given below)

## Training

Train one or more algorithms using:

```bash
python3 src/train.py --agents [sac tqc ddpg td3] --parallel --steps 1000000
```

Options:

- `--agents`: List of algorithms to train (default: sac)
- `--parallel`: Train agents in parallel (using multiple processes)
- `--steps`: Number of environment steps for training (default: 1,000,000)

## Evaluation

Evaluate trained agents using:

```bash
python3 evaluate_agent.py --agent [sac tqc ddpg td3]
```

The evaluation runs 20 episodes for each agent and produces:

- Performance statistics
- Reward distribution plots
- Action distribution analysis
- Videos of best and worst episodes
- Comparison video showing all algorithms side by side

Results are saved to the `evaluation_results/` directory.


Please make sure to change the `MODEL_PATHS` in the `evaluate_agent.py` file to the path of the models incase you want to evaluate your own new models. This is currently pointing to the default directory of our saved models which will exist after training. 

## Results

- Trained models and their performance metrics are saved in the `checkpoints/` directory.
- The performance of all algorithms during training can be found in the `src/checkpoints/all_agents_performance.png` file.
- The evaluation plots for all algorithms can be found in the `evaluation_results/combined_rewards_{timestamp}.png` file.
- The videos of the combined comparison can be found in the `evaluation_results/combined_agent_comparison_{timestamp}.mp4` file.






https://github.com/user-attachments/assets/5951b9b5-76c8-4f45-a715-f17a86e1adec

<img width="1051" alt="Screenshot 2025-04-30 at 4 12 49 PM" src="https://github.com/user-attachments/assets/b2dcac47-0f04-4b89-af6a-907f710b18c4" />

<img width="1119" alt="Screenshot 2025-05-02 at 2 18 34 PM" src="https://github.com/user-attachments/assets/acc796a5-140f-458c-98eb-11cd00e36499" />

