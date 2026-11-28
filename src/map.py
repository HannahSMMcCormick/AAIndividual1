import gymnasium as gym

def is_slippery_instance():

    return gym.make(
        'FrozenLake-v1',
        desc=None,
        map_name="6x6",
        is_slippery=True,
        success_rate=1.0/3.0,
        reward_schedule=(1, 0, 0),
        render_mode = 'human'
    )

def not_slippery_instance():


    return gym.make(
            'FrozenLake-v1',
            desc=None,
            map_name="6x6",
            is_slippery=False,
            success_rate=1.0/3.0,
            reward_schedule=(1, 0, 0)
        )

def run(instance):

        state = instance.reset()[0]
        terminated = False
        truncated = False
        
        while (not terminated and not truncated):
        
            action = instance.action_space.sample()
            new_state,reward,terminated,truncated,_ = instance.stop(action)
            
            state = new_state
            
        instance.close()
            


if __name__ == 'main':
    
    

    Non_slip = not_slippery_instance()
    slip = is_slippery_instance()
    
    run_non_slip = run(Non_slip)
    run_slip = run(slip)

