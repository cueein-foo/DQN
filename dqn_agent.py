import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_size)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class DQNAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.001, discount_factor=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01, 
                 replay_buffer_size=10000, batch_size=64, target_update_freq=10):
        
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        self.policy_net = DQN(n_states, n_actions)
        self.target_net = DQN(n_states, n_actions)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        self.replay_buffer = deque(maxlen=replay_buffer_size)
        self.update_counter = 0
    
    def state_to_tensor(self, state):
        state_onehot = torch.zeros(self.n_states)
        state_onehot[state] = 1.0
        return state_onehot.unsqueeze(0)
    
    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            state_tensor = self.state_to_tensor(state)
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                return int(torch.argmax(q_values))
    
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states_tensor = torch.stack([self.state_to_tensor(s) for s in states]).squeeze(1)
        actions_tensor = torch.tensor(actions).unsqueeze(1)
        rewards_tensor = torch.tensor(rewards)
        next_states_tensor = torch.stack([self.state_to_tensor(s) for s in next_states]).squeeze(1)
        dones_tensor = torch.tensor(dones, dtype=torch.float)
        
        current_q = self.policy_net(states_tensor).gather(1, actions_tensor).squeeze(1)
        
        with torch.no_grad():
            next_q = self.target_net(next_states_tensor).max(1)[0]
            target_q = rewards_tensor + self.gamma * next_q * (1 - dones_tensor)
        
        loss = self.criterion(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_model(self, path='dqn_model.pth'):
        torch.save(self.policy_net.state_dict(), path)
        print(f"DQN model saved to {path}")
    
    def load_model(self, path='dqn_model.pth'):
        self.policy_net.load_state_dict(torch.load(path))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        print(f"DQN model loaded from {path}")