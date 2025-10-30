from libimmortal.env import ImmortalSufferingEnv
import numpy as np

class UpdatedImmortalSufferingEnv(ImmortalSufferingEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_space = np.zeros(103)
        self.action_space = np.zeros(1)

    def reset(self):
        default_observation = super().reset()
        return default_observation[1] # vector obs

    def step(self, action):
        action = int(action[0])
        # if(not isinstance(action[0], int)): # You may change action type in the future
        #     print("ERROR: action should be int") 
        #     return None
        tranformed_action = np.array([(action>>i)&1 for i in range(7, -1, -1)])
        observation, reward, done, info = super().step(tranformed_action)
        return observation['vector'], reward, done, info


    def seed(self, random_seed):
        print("Warning: seed is initialized while init")
        return