//! Five strategies, the same three options, 2000 tries each.
use plato_training_casino::{CasinoConfig, Strategy, TrainingCasino};
use std::collections::HashMap;

fn main() {
    println!(
        "{:<18} {:>6} {:>12} {:>8}",
        "strategy", "best", "tried others", "regret"
    );
    for strategy in [
        Strategy::EpsilonGreedy,
        Strategy::UCB1,
        Strategy::ThompsonSampling,
        Strategy::Softmax,
        Strategy::Hedge,
    ] {
        let mut casino = TrainingCasino::new(CasinoConfig {
            strategy,
            ..CasinoConfig::default()
        });
        for id in ["a", "b", "c"] {
            casino.add_arm(id, id, HashMap::new());
        }
        casino.run(2000, &|id| match id {
            "a" => 0.2,
            "b" => 0.5,
            _ => 0.7,
        });
        let stats = casino.stats();
        println!(
            "{:<18} {:>6} {:>11.1}% {:>8.1}",
            stats.strategy,
            casino.best_arm().map_or("none", |a| a.id.as_str()),
            stats.exploration_rate * 100.0,
            stats.regret
        );
    }
}
