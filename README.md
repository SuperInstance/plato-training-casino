# plato-training-casino
Stochastic training data from fleet knowledge tables. pip install plato-training-casino

The Python package deals rows from small built-in tables.

The Rust crate of the same name is something else: a multi-armed bandit (epsilon-greedy, UCB1, Thompson sampling, softmax and EXP3 under the name Hedge). It picks which option to try next from the rewards you report. It generates no training data.

```toml
[dependencies]
plato-training-casino = "0.2"
```

## Licence

MIT
