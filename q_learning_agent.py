import numpy as np
import torch

class QLearningAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.1, discount_factor=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        self.q_table = torch.zeros(n_states, n_actions)
    
    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            with torch.no_grad():
                return int(torch.argmax(self.q_table[state]))
    
    def learn(self, state, action, reward, next_state, done):
        best_next_q = torch.max(self.q_table[next_state]).item()
        
        target_q = reward + self.gamma * best_next_q * (1 - int(done))
        current_q = self.q_table[state, action].item()
        
        td_error = target_q - current_q
        self.q_table[state, action] += self.lr * td_error
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_model(self, path='q_table.pth'):
        torch.save(self.q_table, path)
        print(f"Q-table saved to {path}")
    
    def load_model(self, path='q_table.pth'):
        self.q_table = torch.load(path)
        print(f"Q-table loaded from {path}")