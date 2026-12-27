use plato_training_casino::*;
use std::collections::HashMap;

fn casino(strategy: Strategy, arms: &[&str]) -> TrainingCasino {
    let mut c = TrainingCasino::new(CasinoConfig {
        strategy,
        ..Default::default()
    });
    for a in arms {
        c.add_arm(a, a, HashMap::new());
    }
    c
}

#[test]
fn the_mean_is_the_mean() {
    let mut c = casino(Strategy::UCB1, &["a"]);
    let rewards = [1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.25];
    for r in rewards {
        c.update("a", r);
    }
    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / rewards.len() as f64;
    let arm = c.arm_stats()[0];
    assert!(
        (arm.mean_reward - mean).abs() < 1e-12,
        "{}",
        arm.mean_reward
    );
    assert!((arm.variance - var).abs() < 1e-12, "{}", arm.variance);
}

/// Every strategy should spend most pulls on the arm that pays.
#[test]
fn every_strategy_learns_the_better_arm() {
    for s in [
        Strategy::EpsilonGreedy,
        Strategy::UCB1,
        Strategy::ThompsonSampling,
        Strategy::Softmax,
        Strategy::Hedge,
    ] {
        let mut c = casino(s.clone(), &["a", "good", "z"]);
        let picks = c.run(4000, &|arm| if arm == "good" { 0.9 } else { 0.1 });
        let good = picks[2000..].iter().filter(|r| r.arm_id == "good").count();
        let floor = if s == Strategy::Softmax { 800 } else { 1200 };
        assert!(good > floor, "{s:?}: {good}");
    }
}

/// Thompson with no data samples Beta(3, 1) against Beta(1, 1): P = 3/4.
#[test]
fn thompson_samples_follow_the_beta_posterior() {
    let mut wins = 0;
    let n = 20_000;
    let mut c = casino(Strategy::ThompsonSampling, &["a", "b"]);
    c.update("a", 1.0);
    c.update("a", 1.0);
    for _ in 0..n {
        if c.select().as_deref() == Some("a") {
            wins += 1;
        }
    }
    let p = wins as f64 / n as f64;
    assert!((p - 0.75).abs() < 0.015, "{p}");
}

#[test]
fn rewards_that_are_not_numbers_are_refused() {
    let mut c = casino(Strategy::UCB1, &["a", "b"]);
    assert!(!c.update("a", f64::NAN));
    assert!(!c.update("a", f64::INFINITY));
    assert_eq!(c.stats().total_pulls, 0);
}

#[test]
fn replacing_an_arm_removes_its_pulls() {
    let mut c = casino(Strategy::UCB1, &["a", "b"]);
    c.update("a", 1.0);
    c.add_arm("a", "a", HashMap::new());
    assert_eq!(c.stats().total_pulls, 0);
    assert_eq!(c.stats().total_reward, 0.0);
}
