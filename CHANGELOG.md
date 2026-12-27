# Changelog

## 0.2.0 (Rust crate)

- The mean was almost only the last reward. It is now the mean; `decay_rate` (default 1.0) discounts older rewards.
- `Hedge` chose the worst arm. It is now EXP3.
- Thompson sampling used a uniform number where a normal one is needed.
- Unusable rewards are refused; replacing an arm removes its pulls from the totals; `run` is bounded.
- The description says it is a bandit and generates no training data.
- Removed unmeasured speed figures and a description of merging that does not exist from the docs.
