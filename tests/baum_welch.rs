// SPDX-License-Identifier: MIT
//! Baum-Welch behavior tests.

use markov_chimera::em::{baum_welch, BaumWelchConfig};
use markov_chimera::hmm::{DiscreteHmm, GaussianHmm, Model, Observation};
use markov_chimera::inference::forward;
use markov_chimera::rng::Rng;

fn total_log_likelihood(model: &Model, sequences: &[Vec<Observation>]) -> f64 {
    sequences
        .iter()
        .map(|sequence| forward(model, sequence).unwrap().log_likelihood)
        .sum()
}

#[test]
fn discrete_training_increases_likelihood() {
    let mut rng = Rng::seeded(21);
    let truth = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
    let mut sequences = Vec::new();
    for _ in 0..6 {
        sequences.push(truth.sample(30, &mut rng).unwrap().1);
    }
    let mut model = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
    let before = total_log_likelihood(&model, &sequences);
    let history = baum_welch(&mut model, &sequences, &BaumWelchConfig::default()).unwrap();
    assert!(!history.is_empty());
    assert!(history.last().unwrap() > &before);
    for pair in history.windows(2) {
        assert!(pair[1] + 1e-6 >= pair[0]);
    }
}

#[test]
fn gaussian_training_increases_likelihood() {
    let mut rng = Rng::seeded(5);
    let truth = Model::Gaussian(GaussianHmm::random(2, 2, &mut rng).unwrap());
    let mut sequences = Vec::new();
    for _ in 0..5 {
        sequences.push(truth.sample(25, &mut rng).unwrap().1);
    }
    let mut model = Model::Gaussian(GaussianHmm::random(2, 2, &mut rng).unwrap());
    let before = total_log_likelihood(&model, &sequences);
    let history = baum_welch(&mut model, &sequences, &BaumWelchConfig::default()).unwrap();
    assert!(!history.is_empty());
    assert!(history.last().unwrap() > &before);
}

#[test]
fn training_is_deterministic_for_the_same_start_and_data() {
    let mut rng = Rng::seeded(31);
    let truth = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
    let mut sequences = Vec::new();
    for _ in 0..4 {
        sequences.push(truth.sample(20, &mut rng).unwrap().1);
    }
    let mut first = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
    let mut second = first.clone();
    let config = BaumWelchConfig::default();
    let first_history = baum_welch(&mut first, &sequences, &config).unwrap();
    let second_history = baum_welch(&mut second, &sequences, &config).unwrap();
    assert_eq!(first_history, second_history);
}

#[test]
fn empty_training_set_is_rejected() {
    let mut rng = Rng::seeded(1);
    let mut model = Model::Discrete(DiscreteHmm::random(2, 2, &mut rng).unwrap());
    assert!(baum_welch(&mut model, &[], &BaumWelchConfig::default()).is_err());
}
