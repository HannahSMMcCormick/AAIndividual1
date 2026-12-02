import pickle

import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
import numpy as np
import matplotlib.pyplot as plt


def is_slippery_instance(desc):

    return gym.make(
        'FrozenLake-v1',
        desc=desc,
        is_slippery=True,
        success_rate=1.0/3.0,
        reward_schedule=(1, 0, 0),
        render_mode=None
    )

def not_slippery_instance(desc):


    return gym.make(
            'FrozenLake-v1',
            desc=desc,
            is_slippery=False,
            success_rate=1.0/3.0,
            reward_schedule=(1, 0, 0),
            render_mode=None
        )

def run(instance, episodes, method_name):
    
    q = np.zeros((instance.observation_space.n, instance.action_space.n))
    
    learning_rate = 0.9
    discount = 0.9
    
    epsilon = 1
    epsilon_decay_rate = 0.0001
    rng = np.random.default_rng()

    rewards_per_episode = np.zeros(episodes)

    for i in range(episodes):
        
        state = instance.reset()[0]
        terminated = False
        truncated = False
        
        while (not terminated and not truncated):
            
            
            if rng.random() < epsilon:
                action = instance.action_space.sample()
            
            else:
                action = np.argmax(q[state,:])
        
            new_state,reward,terminated,truncated,_ = instance.step(action)
            
            q[state,action] = q[state,action] + learning_rate * (reward + discount * np.max(q[new_state,:]) - q[state,action])
            
            state = new_state
            
            
        epsilon = max(epsilon - epsilon_decay_rate, 0.01)
        
        if reward == 1:
            rewards_per_episode[i] = 1
            
    instance.close()
        
    sum_rewards = np.zeros(episodes)
    for i in range(episodes):
        sum_rewards[i] = np.sum(rewards_per_episode[max(0, i-100):(i+1)])

    plt.figure()
    plt.plot(sum_rewards)
    plt.title("Sum of rewards over 100 episodes")
    plt.xlabel("Episode")
    plt.ylabel("Sum of rewards")
    plt.savefig(f'FrozenLake_6x6_{method_name}.png')
    plt.close()

    with open(f'FrozenLake_6x6_{method_name}.pkl', 'wb') as f:
        pickle.dump(q, f)



if __name__ == '__main__':
    
    

    desc = generate_random_map(size=6)
    Non_slip = not_slippery_instance(desc)
    slip = is_slippery_instance(desc)
    
    run(Non_slip, 15000, "non_slippery")
    run(slip, 15000, "slippery")

