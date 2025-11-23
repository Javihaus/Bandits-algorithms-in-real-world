# Multi-Armed Bandit Algorithms in Real-World Applications

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

> **Reinforcement Learning is not just for playing games** — How multi-armed bandits can help a startup optimize real business decisions.

This repository demonstrates practical applications of multi-armed bandit algorithms to solve real-world optimization problems, specifically in supply chain and product selection scenarios.

## Table of Contents

- [Introduction to Reinforcement Learning](#introduction-to-reinforcement-learning)
- [The Multi-Armed Bandit Problem](#the-multi-armed-bandit-problem)
- [Exploration vs. Exploitation Trade-off](#exploration-vs-exploitation-trade-off)
- [Algorithms Implemented](#algorithms-implemented)
  - [Epsilon-Greedy](#1-epsilon-greedy-algorithm)
  - [Upper Confidence Bound (UCB)](#2-upper-confidence-bound-ucb)
- [Real-World Application: Supply Chain Optimization](#real-world-application-supply-chain-optimization)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [References](#references)
- [Author](#author)
- [License](#license)

---

## Introduction to Reinforcement Learning

Reinforcement Learning (RL) is a paradigm of machine learning where an **agent** learns to make decisions by interacting with an **environment**. Unlike supervised learning, where the model learns from labeled data, RL agents learn from the consequences of their actions.

### Core Concepts

| Concept | Description |
|---------|-------------|
| **Agent** | The learner or decision-maker |
| **Environment** | Everything the agent interacts with |
| **State (S)** | The current situation of the agent |
| **Action (A)** | A choice made by the agent |
| **Reward (R)** | Feedback signal from the environment |
| **Policy (π)** | The agent's strategy for choosing actions |
| **Value Function (V)** | Expected cumulative reward from a state |

### The RL Loop

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│    ┌─────────┐    Action (A)      ┌─────────────┐      │
│    │         │ ─────────────────► │             │      │
│    │  Agent  │                    │ Environment │      │
│    │         │ ◄───────────────── │             │      │
│    └─────────┘  Reward (R),       └─────────────┘      │
│                 New State (S')                          │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

The agent observes the current state, takes an action based on its policy, receives a reward, and transitions to a new state. The goal is to learn a policy that maximizes the **cumulative reward** over time.

---

## The Multi-Armed Bandit Problem

The **Multi-Armed Bandit (MAB)** problem is a simplified RL problem that captures the essence of the exploration-exploitation dilemma.

### The Classic Analogy

Imagine a gambler facing a row of slot machines (one-armed bandits), each with an unknown probability distribution of payouts. The gambler must decide which machines to play to maximize total winnings over a series of trials.

```
    🎰        🎰        🎰        🎰        🎰
   Arm 1     Arm 2     Arm 3     Arm 4     Arm 5
   μ = ?     μ = ?     μ = ?     μ = ?     μ = ?
```

### Formal Definition

- **K arms** (actions), each with an unknown reward distribution
- At each time step t, the agent:
  1. Selects an arm `A_t ∈ {1, 2, ..., K}`
  2. Receives a reward `R_t ~ P(r | A_t)`
- **Goal**: Maximize cumulative reward over T time steps

### Key Metrics

**Expected Reward:**
```
Q(a) = E[R | A = a]
```

**Regret** — The difference between optimal and actual performance:
```
Regret(T) = T · μ* - Σ R_t
```
where `μ*` is the expected reward of the optimal arm.

---

## Exploration vs. Exploitation Trade-off

This is the fundamental challenge in bandit problems:

| Strategy | Description | Pros | Cons |
|----------|-------------|------|------|
| **Exploration** | Try different arms to gather information | Discover better options | Short-term loss |
| **Exploitation** | Use current best-known arm | Immediate reward | Miss better options |

The key insight is that **pure exploitation** can lead to suboptimal results if we get stuck on a locally good arm, while **pure exploration** wastes resources on known bad arms.

---

## Algorithms Implemented

### 1. Epsilon-Greedy Algorithm

The simplest approach to balance exploration and exploitation.

#### How It Works

```
With probability (1 - ε): Choose the best known arm (exploit)
With probability ε:       Choose a random arm (explore)
```

#### Algorithm Pseudocode

```
Initialize Q(a) = 0 for all arms
Initialize N(a) = 0 for all arms

For each time step t:
    With probability ε:
        A_t = random arm
    Otherwise:
        A_t = argmax_a Q(a)

    Receive reward R_t
    N(A_t) += 1
    Q(A_t) += (1/N(A_t)) * (R_t - Q(A_t))  # Incremental mean update
```

#### Key Parameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| **ε (epsilon)** | Exploration rate | 0.01 - 0.5 |
| **ε-decay** | Reduce exploration over time | 0.99 - 0.999 |

#### Implementation

```python
def epsilon_greedy(env, nb_total, eps, eps_factor=1.0):
    Q = np.zeros(env.size)   # Average reward for each arm
    N = np.zeros(env.size)   # Number of times each arm pulled
    rewards = []

    for _ in range(nb_total):
        if np.random.rand() > eps:
            A = np.random.choice(np.flatnonzero(Q == Q.max()))
        else:
            A = np.random.randint(env.size)

        R = env.step(A)
        N[A] += 1
        Q[A] += (1/N[A]) * (R - Q[A])  # Incremental mean
        eps *= eps_factor               # Optional decay
        rewards.append(R)

    return Q, np.array(rewards)
```

### 2. Upper Confidence Bound (UCB)

A more sophisticated approach that automatically balances exploration and exploitation using **optimism in the face of uncertainty**.

#### The UCB Principle

Select arms based on their **upper confidence bound** — an optimistic estimate of their true value:

```
UCB(a) = Q(a) + c · √(ln(t) / N(a))
         ─────   ─────────────────────
         exploit      explore
```

Where:
- `Q(a)` is the estimated value of arm a
- `N(a)` is the number of times arm a has been pulled
- `t` is the total number of steps
- `c` is the exploration parameter (typically √2)

#### Why It Works

- Arms with **high estimated value** get selected (exploitation)
- Arms with **high uncertainty** (low N) get selected (exploration)
- As N(a) increases, the confidence interval shrinks
- Guarantees logarithmic regret bounds

#### Algorithm Pseudocode

```
Initialize V(a) = 0, N(a) = 0 for all arms

For each time step t:
    If t ≤ K:  # Pull each arm once
        A_t = t
    Else:
        A_t = argmax_a [V(a)/N(a) + c · √(ln(Σ N) / N(a))]

    Receive reward R_t
    N(A_t) += 1
    V(A_t) += R_t
```

#### Implementation

```python
def upper_confidence_bound(env, nb_total, c_param):
    V = np.zeros(env.size)   # Sum of rewards for each arm
    N = np.zeros(env.size)   # Number of times each arm pulled
    rewards = []

    for k in range(nb_total):
        if k < env.size:     # Visit each arm at least once
            A = k
        else:
            scores = V/N + c_param * np.sqrt(np.log(N.sum()) / N)
            A = np.random.choice(np.flatnonzero(scores == scores.max()))

        R = env.step(A)
        N[A] += 1
        V[A] += R
        rewards.append(R)

    Q = V / N
    return Q, np.array(rewards)
```

---

## Real-World Application: Supply Chain Optimization

### The Business Problem

A startup needs to select which products to stock from a catalog of 10 accessories. Each product has an unknown sales potential (market size), and the company has limited resources to test products.

### Environment Setup

```python
# Market size distribution (normalized sales potential)
market_sizes = [0.11, 0.03, 0.08, 0.05, 0.16, 0.13, 0.06, 0.16, 0.03, 0.19]

class BanditEnv:
    def __init__(self):
        self.size = 10
        self.means = market_sizes

    def step(self, action):
        # Reward sampled from normal distribution
        reward = np.random.normal(loc=self.means[action],
                                  scale=self.means[action])
        return reward
```

### Mapping Bandits to Business

| Bandit Concept | Business Interpretation |
|----------------|------------------------|
| Arm | Product/Accessory |
| Pull | Marketing campaign / Inventory allocation |
| Reward | Sales revenue / Conversion rate |
| Regret | Opportunity cost vs. best product |

---

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Javihaus/Bandits-algorithms-in-real-world.git
   cd Bandits-algorithms-in-real-world
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy plotly jupyter
   ```

3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Sup_Chain_Bandit_Algorithms.ipynb
   ```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥1.19.0 | Numerical computations |
| `plotly` | ≥4.14.0 | Interactive visualizations |
| `jupyter` | ≥1.0.0 | Notebook environment |

---

## Usage

### Running the Notebook

Open `Sup_Chain_Bandit_Algorithms.ipynb` in Jupyter and execute cells sequentially to:

1. **Define the environment** — Set up the multi-armed bandit with 10 products
2. **Run Epsilon-Greedy** — Test with different epsilon values (0, 0.1, 0.5)
3. **Run UCB** — Compare performance with c=√2
4. **Analyze results** — View cumulative rewards and regrets

### Quick Start Code

```python
import numpy as np

# Define environment
market_sizes = [0.11, 0.03, 0.08, 0.05, 0.16, 0.13, 0.06, 0.16, 0.03, 0.19]

class BanditEnv:
    def __init__(self):
        self.size = 10
        self.means = market_sizes

    def step(self, action):
        return np.random.normal(loc=self.means[action], scale=self.means[action])

# Run algorithms
env = BanditEnv()
Q_eps, rewards_eps = epsilon_greedy(env, nb_total=1000, eps=0.1)
Q_ucb, rewards_ucb = upper_confidence_bound(env, nb_total=1000, c_param=np.sqrt(2))

# Compare cumulative rewards
print(f"Epsilon-Greedy total reward: {rewards_eps.sum():.2f}")
print(f"UCB total reward: {rewards_ucb.sum():.2f}")
```

---

## Results

### Algorithm Comparison

| Algorithm | Exploration Method | Cumulative Regret | Best For |
|-----------|-------------------|-------------------|----------|
| ε-Greedy (ε=0) | None | High (gets stuck) | Known optimal arm |
| ε-Greedy (ε=0.1) | Random | Moderate | Simple problems |
| ε-Greedy (ε=0.5) | High random | High (over-explores) | High uncertainty |
| UCB (c=√2) | Confidence-based | Low | Unknown distributions |

### Key Findings

1. **ε=0 (Pure Exploitation)**: Often gets stuck on suboptimal arms discovered early
2. **ε=0.1**: Good balance for many problems, but exploration is random
3. **ε=0.5**: Too much exploration wastes resources on known bad arms
4. **UCB**: Automatically adapts exploration based on uncertainty, achieving lower regret

### Visual Results

The notebook includes interactive Plotly visualizations showing:
- **Q-value predictions** vs. actual market sizes
- **Cumulative reward** curves over time
- **Cumulative regret** comparison between algorithms

---

## Extending This Work

### Other Bandit Algorithms to Explore

| Algorithm | Key Idea |
|-----------|----------|
| **Thompson Sampling** | Bayesian approach with posterior sampling |
| **Gradient Bandit** | Learn action preferences via gradient ascent |
| **Contextual Bandits** | Include state/context information |
| **LinUCB** | Linear models with UCB for contextual bandits |

### Real-World Applications

- **A/B Testing** — Adaptive website optimization
- **Clinical Trials** — Adaptive treatment assignment
- **Recommendation Systems** — Content personalization
- **Ad Placement** — Click-through rate optimization
- **Dynamic Pricing** — Price optimization

---

## References

### Academic Resources

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Lattimore, T., & Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press.
3. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning*, 47(2), 235-256.

### Online Resources

- [Bandit Algorithms Book & Tutorial](https://banditalgs.com/)
- [Stanford CS234: Reinforcement Learning](http://web.stanford.edu/class/cs234/)
- [David Silver's RL Course](https://www.davidsilver.uk/teaching/)

---

## Author

**Javier Marín**
Email: javier@jmarin.info

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2021 Javier Marin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
