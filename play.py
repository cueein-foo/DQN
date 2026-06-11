import time
from game import MazeGame
from q_learning_agent import QLearningAgent

def play():
    game = MazeGame()
    agent = QLearningAgent(game.n_states, game.n_actions)
    
    try:
        agent.load_model()
        agent.epsilon = 0.0
    except:
        print("No saved model found. Please train first!")
        return
    
    state = game.reset()
    done = False
    steps = 0
    
    print("Playing the game with trained agent:")
    game.render()
    time.sleep(0.5)
    
    while not done and steps < 50:
        action = agent.choose_action(state)
        print(f"Action: {game.action_space[action]}")
        state, reward, done, _ = game.step(action)
        game.render()
        time.sleep(0.5)
        steps += 1
    
    if game.agent_pos == game.goal_pos:
        print("🎉 Success! Agent reached the goal!")
    else:
        print("😢 Failed! Agent hit an obstacle or timed out.")

if __name__ == "__main__":
    play()