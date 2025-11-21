import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gym

# ----- Policy / Value Networks -----
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.fc(x)

class ValueNet(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(x)

# ----- PPO Update -----
def ppo_update(policy, value, optimizer_policy, optimizer_value,
               states, actions, rewards, old_probs, gamma=0.99, eps_clip=0.2):

    states = torch.FloatTensor(states)
    actions = torch.LongTensor(actions)
    rewards = torch.FloatTensor(rewards)
    old_probs = torch.FloatTensor(old_probs)

    # Compute advantages
    values = value(states).squeeze()
    advantages = rewards - values.detach()

    # Compute new log probabilities
    new_probs = policy(states).gather(1, actions.unsqueeze(1)).squeeze()

    # Ratio
    ratio = new_probs / old_probs

    # Clipped PPO objective
    clip = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip)
    actor_loss = -torch.min(ratio * advantages, clip * advantages).mean()

    # Critic loss
    critic_loss = nn.MSELoss()(values, rewards)

    optimizer_policy.zero_grad()
    actor_loss.backward()
    optimizer_policy.step()

    optimizer_value.zero_grad()
    critic_loss.backward()
    optimizer_value.step()


def train_manual_ppo():
    print("TRAINING FUNCTION STARTED (Manual PPO - CartPole)")

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNet(state_dim, action_dim)
    value = ValueNet(state_dim)

    optimizer_policy = optim.Adam(policy.parameters(), lr=3e-4)
    optimizer_value = optim.Adam(value.parameters(), lr=3e-4)

    for episode in range(10):
        state = env.reset()
        done = False
        states, actions, rewards, old_probs = [], [], [], []

        while not done:
            state_t = torch.FloatTensor(state)
            action_probs = policy(state_t)
            action = np.random.choice(action_dim, p=action_probs.detach().numpy())

            next_state, reward, done, _ = env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            old_probs.append(action_probs[action].item())

            state = next_state

        ppo_update(policy, value, optimizer_policy, optimizer_value,
                   states, actions, rewards, old_probs)

        print(f"Episode {episode+1}: Total Reward = {sum(rewards)}")


if __name__ == "__main__":
    train_manual_ppo()
