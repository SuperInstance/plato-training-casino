# plato-training-casino

Two different things share this name.

- **The Rust crate** chooses between options by trying them. You have several
  options, you don't know which is best, and each try gives a score. The crate picks
  what to try next, so that good options are tried more and poor ones less. This is
  called a multi-armed bandit.
- **The Python package** deals rows from small built-in tables
  (`pip install plato-training-casino`). See [ARCHITECTURE.md](ARCHITECTURE.md).

The rest of this page is about the Rust crate. It generates no training data.

## Quick start

```toml
[dependencies]
plato-training-casino = "0.2"
```

```rust
use plato_training_casino::{CasinoConfig, Strategy, TrainingCasino};
use std::collections::HashMap;

let mut casino = TrainingCasino::new(CasinoConfig {
    strategy: Strategy::UCB1,
    ..CasinoConfig::default()
});
// An id, a label, and any settings you want to keep beside it.
casino.add_arm("small", "small batches", HashMap::new());
casino.add_arm("large", "large batches", HashMap::new());

for _ in 0..200 {
    let arm = casino.select().unwrap(); // what to try next
    let score = if arm == "large" { 0.8 } else { 0.3 }; // your own measurement
    assert!(casino.update(&arm, score)); // tell it how that went
}

assert_eq!(casino.best_arm().unwrap().id, "large");
assert!(casino.exploration_rate() < 0.25); // few tries went to the other one
```

`cargo run --example compare_strategies` runs all five strategies on the same problem.

## Which strategy

| `Strategy` | How it picks | Setting in `CasinoConfig` | Scores |
|---|---|---|---|
| `EpsilonGreedy` | the best so far, and now and then a random one | `epsilon`: how often it is random | any |
| `UCB1` | the best so far plus a bonus for options tried little; no randomness | `confidence`: size of the bonus | any; the default bonus suits 0 to 1 |
| `ThompsonSampling` | a random guess at each option's true score, then the highest | `alpha`, `beta`: the starting belief | 0 to 1 only |
| `Softmax` | at random, better ones more often | `temperature`: lower is greedier | any |
| `Hedge` | the EXP3 method, for scores that may change over time | none | 0 to 1 only |

Start with `UCB1`. `decay_rate` below 1.0 makes older scores count less in the average.
It affects `EpsilonGreedy`, `UCB1` and `Softmax`.

## API

| Call | Result |
|---|---|
| `TrainingCasino::new(config)` | no options yet |
| `.add_arm(id, label, parameters)` | adds an option; the same id again starts it over |
| `.select()` | `Option<String>`: the id to try; `None` with no options |
| `.update(id, score)` | `bool`: `false`, with nothing recorded, for an unknown id or a score the strategy cannot use |
| `.step(&\|id\| score)`, `.run(n, &\|id\| score)` | select, score and update in one call, once or `n` times |
| `.best_arm()`, `.arm_stats()` | the best `Arm` so far; all of them, best first |
| `.regret()` | how much more you would have scored by always using the best one |
| `.exploration_rate()` | the share of tries that went to the others |
| `.stats()`, `.reset()` | a summary; forget all scores |

An `Arm` has `id`, `label`, `pulls`, `rewards`, `mean_reward`, `variance` and `parameters`.

The random numbers come from a fixed seed, so a run repeats exactly. Don't use them
for security.

## Where it fits

- [ergodic-transport-rs](https://github.com/SuperInstance/ergodic-transport-rs) is for sharing one budget between options you already understand.
- [plato-tile-scorer](https://github.com/SuperInstance/plato-tile-scorer) ranks stored answers; its weights are something you could tune with this crate.

See [CHANGELOG.md](CHANGELOG.md) for changes.

## License

MIT
