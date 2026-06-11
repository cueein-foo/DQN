import numpy as np
from game import MazeGame
from dqn_agent import DQNAgent

def train_dqn(episodes=2000, max_steps=100):
    game = MazeGame()
    agent = DQNAgent(game.n_states, game.n_actions)
    
    rewards_history = []
    success_history = []
    
    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, done, _ = game.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            agent.learn()
            
            state = next_state
            total_reward += reward
            steps += 1
        
        agent.decay_epsilon()
        
        rewards_history.append(total_reward)
        success_history.append(1 if game.agent_pos == game.goal_pos else 0)
        
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            success_rate = np.mean(success_history[-100:])
            print(f"Episode {episode+1}/{episodes}, Avg Reward: {avg_reward:.2f}, Success Rate: {success_rate:.2f}, Epsilon: {agent.epsilon:.4f}")
    
    agent.save_model()
    
    print("\nDQN Training completed!")
    print(f"Final Success Rate: {np.mean(success_history[-100:]):.2f}")
    
    return agent, rewards_history, success_history

if __name__ == "__main__":
    train_dqn(episodes=3000, max_steps=50)