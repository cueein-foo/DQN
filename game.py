import numpy as np

class MazeGame:
    def __init__(self):
        self.grid_size = 4
        self.start_pos = (0, 0)
        self.goal_pos = (2, 2)
        self.obstacles = [(1, 2), (2, 1)]
        
        self.agent_pos = self.start_pos
        self.done = False
        self.steps = 0
        
        self.action_space = ['up', 'down', 'left', 'right']
        self.n_actions = len(self.action_space)
        self.n_states = self.grid_size * self.grid_size
    
    def get_state(self):
        return self.agent_pos[0] * self.grid_size + self.agent_pos[1]
    
    def reset(self):
        self.agent_pos = self.start_pos
        self.done = False
        self.steps = 0
        return self.get_state()
    
    def step(self, action):
        if self.done:
            return self.get_state(), 0, self.done, {}
        
        self.steps += 1
        
        dx, dy = 0, 0
        if action == 0:  # up
            dx = -1
        elif action == 1:  # down
            dx = 1
        elif action == 2:  # left
            dy = -1
        elif action == 3:  # right
            dy = 1
        
        new_x = self.agent_pos[0] + dx
        new_y = self.agent_pos[1] + dy
        
        if new_x < 0 or new_x >= self.grid_size or new_y < 0 or new_y >= self.grid_size:
            reward = -0.1
            return self.get_state(), reward, self.done, {}
        
        if (new_x, new_y) in self.obstacles:
            reward = -1.0
            self.done = True
            return self.get_state(), reward, self.done, {}
        
        self.agent_pos = (new_x, new_y)
        
        if self.agent_pos == self.goal_pos:
            reward = 1.0
            self.done = True
        else:
            reward = -0.01
        
        return self.get_state(), reward, self.done, {}
    
    def render(self):
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = 'X'
        
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        
        grid[self.agent_pos[0]][self.agent_pos[1]] = 'A'
        
        print("Current State:")
        for row in grid:
            print(' '.join(row))
        print(f"Steps: {self.steps}")
        print("-" * 10)

if __name__ == "__main__":
    game = MazeGame()
    game.render()
    
    actions = [3, 3, 3, 1, 1, 1]
    for i, action in enumerate(actions):
        print(f"Step {i+1}, Action: {game.action_space[action]}")
        state, reward, done, _ = game.step(action)
        game.render()
        if done:
            print(f"Game Over! Reward: {reward}")
            break