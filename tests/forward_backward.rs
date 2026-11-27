// SPDX-License-Identifier: MIT
//! Forward-backward and posterior consistency tests.

use markov_chimera::hmm::{DiscreteHmm, Model, Observation};
use markov_chimera::inference::{forward, posterior, scaled_forward};

fn tiny_model() -> Model {
    Model::Discrete(
        DiscreteHmm::new(
            vec![0.6, 0.4],
            vec![vec![0.8, 0.2], vec![0.3, 0.7]],
            vec![vec![0.9, 0.1], vec![0.2, 0.8]],
        )
        .unwrap(),
    )
}

#[test]
fn log_forward_matches_brute_force() {
    let model = tiny_model();
    let observations = vec![
        Observation::Discrete(0),
        Observation::Discrete(1),
        Observation::Discrete(1),
    ];
    let result = forward(&model, &observations).unwrap();

    let mut brute_force = 0.0;
    for s0 in 0..2 {
        for s1 in 0..2 {
            for s2 in 0..2 {
                let mut probability = model.initial()[s0]
                    * model.log_emission(s0, &observations[0]).unwrap().exp();
                probability *= model.transition()[s0][s1];
                probability *= model.log_emission(s1, &observations[1]).unwrap().exp();
                probability *= model.transition()[s1][s2];
                probability *= model.log_emission(s2, &observations[2]).unwrap().exp();
                brute_force += probability;
            }
        }
    }
    assert!((result.log_likelihood.exp() - brute_force).abs() < 1e-10);
}

#[test]
fn scaled_forward_matches_log_space() {
    let model = tiny_model();
    let observations = vec![
        Observation::Discrete(1),
        Observation::Discrete(1),
        Observation::Discrete(0),
        Observation::Discrete(1),
        Observation::Discrete(0),
    ];
    let log_result = forward(&model, &observations).unwrap();
    let (scaled, alpha) = scaled_forward(&model, &observations).unwrap();
    assert!((log_result.log_likelihood.exp() - scaled).abs() < 1e-9);
    for row in alpha {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}

#[test]
fn posterior_rows_are_distributions() {
    let model = tiny_model();
    let observations = vec![Observation::Discrete(0), Observation::Discrete(1)];
    let result = posterior(&model, &observations).unwrap();
    for row in result.gamma {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}

#[test]
fn empty_and_mismatched_sequences_are_rejected() {
    let model = tiny_model();
    assert!(forward(&model, &[]).is_err());
    assert!(forward(&model, &[Observation::Gaussian(vec![0.0])]).is_err());
    assert!(forward(&model, &[Observation::Discrete(9)]).is_err());
}
