import torch

def view_q_table(path='q_table.pth'):
    q_table = torch.load(path)
    print("Q-table shape:", q_table.shape)
    print("\nQ-table values (行=状态, 列=动作[up, down, left, right]):")
    print("-" * 60)
    
    actions = ['up', 'down', 'left', 'right']
    
    for state in range(q_table.shape[0]):
        row = q_table[state].numpy()
        print(f"状态 {state:2d} ({state//4},{state%4}):  {row}")
        print(f"        最佳动作: {actions[row.argmax()]}")
    
    print("\n位置坐标说明:")
    print("(0,0) (0,1) (0,2) (0,3)")
    print("(1,0) (1,1) (1,2) (1,3)")
    print("(2,0) (2,1) (2,2) (2,3)")
    print("(3,0) (3,1) (3,2) (3,3)")
    print("\nA=起点(0,0), G=终点(2,2), X=障碍物(1,2)(2,1)")

if __name__ == "__main__":
    view_q_table()