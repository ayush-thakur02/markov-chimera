// SPDX-License-Identifier: MIT
//! Viterbi correctness tests.

use markov_chimera::hmm::{DiscreteHmm, Model, Observation};
use markov_chimera::inference::viterbi;

fn model() -> Model {
    Model::Discrete(
        DiscreteHmm::new(
            vec![0.5, 0.5],
            vec![vec![0.9, 0.1], vec![0.2, 0.8]],
            vec![vec![0.8, 0.2], vec![0.1, 0.9]],
        )
        .unwrap(),
    )
}

#[test]
fn viterbi_matches_brute_force_best_path() {
    let model = model();
    let observations = vec![
        Observation::Discrete(0),
        Observation::Discrete(1),
        Observation::Discrete(1),
    ];
    let result = viterbi(&model, &observations).unwrap();

    let mut best_log_probability = f64::NEG_INFINITY;
    let mut best_path = vec![0usize; 3];
    for s0 in 0..2 {
        for s1 in 0..2 {
            for s2 in 0..2 {
                let path = [s0, s1, s2];
                let mut probability = model.initial()[s0]
                    * model.log_emission(s0, &observations[0]).unwrap().exp();
                probability *= model.transition()[s0][s1];
                probability *= model.log_emission(s1, &observations[1]).unwrap().exp();
                probability *= model.transition()[s1][s2];
                probability *= model.log_emission(s2, &observations[2]).unwrap().exp();
                let log_probability = probability.ln();
                if log_probability > best_log_probability {
                    best_log_probability = log_probability;
                    best_path = path.to_vec();
                }
            }
        }
    }
    assert!((result.log_probability - best_log_probability).abs() < 1e-10);
    assert_eq!(result.path, best_path);

    let mut probability = model.initial()[result.path[0]]
        * model
            .log_emission(result.path[0], &observations[0])
            .unwrap()
            .exp();
    for time in 1..3 {
        probability *= model.transition()[result.path[time - 1]][result.path[time]];
        probability *= model
            .log_emission(result.path[time], &observations[time])
            .unwrap()
            .exp();
    }
    assert!((result.log_probability - probability.ln()).abs() < 1e-10);
}

#[test]
fn viterbi_rejects_invalid_sequences() {
    let model = model();
    assert!(viterbi(&model, &[]).is_err());
    assert!(viterbi(&model, &[Observation::Gaussian(vec![0.0, 1.0])]).is_err());
}
