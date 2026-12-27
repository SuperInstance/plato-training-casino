# Architecture: plato-training-casino

## Language Choice: Rust

### Why Rust

A small typed library with no service to run. No speed comparison with
Python has been measured.

### Why not OpenAI Gym / Ray RLlib

RLlib is excellent for complex RL (PPO, SAC, DQN). Our use case is simpler:
pure multi-armed bandit with UCB/Thompson/epsilon-greedy. No neural network,
no environment simulation. 500-line Rust crate > 500K-line RL framework.

### Strategies Implemented

1. **Epsilon-Greedy**: Random exploration with probability ε, exploit best otherwise
2. **UCB1**: Upper Confidence Bound — balances exploration via √(ln(n)/k)
3. **Thompson Sampling**: Bayesian — sample from posterior Beta(α+reward, β+failure)
4. **Softmax**: Boltzmann distribution over rewards with temperature
5. **Hedge**: EXP3, multiplicative weights on importance-weighted rewards

### Future: Distributed Bandits

Not implemented. A `TrainingCasino` is one local bandit; it does not merge
statistics with others.

### RNG Choice

We use a simple LCG (Linear Congruential Generator) instead of a cryptographic
RNG. Why? Deterministic for reproducibility, no external dep.
Not suitable for security — only for training strategy selection.
