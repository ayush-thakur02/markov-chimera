// SPDX-License-Identifier: MIT
//! Model serialization integration tests.

use std::time::{SystemTime, UNIX_EPOCH};

use markov_chimera::hmm::{DiscreteHmm, GaussianHmm, Model};
use markov_chimera::io::{load_model, save_model};

fn path(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("markov-chimera-{label}-{nanos}.model"))
}

#[test]
fn discrete_model_round_trips() {
    let model = Model::Discrete(
        DiscreteHmm::new(
            vec![0.6, 0.4],
            vec![vec![0.8, 0.2], vec![0.3, 0.7]],
            vec![vec![0.9, 0.1], vec![0.2, 0.8]],
        )
        .unwrap(),
    );
    let path = path("discrete");
    save_model(&path, &model).unwrap();
    let loaded = load_model(&path).unwrap();
    match (&model, &loaded) {
        (Model::Discrete(a), Model::Discrete(b)) => {
            assert_eq!(a.initial, b.initial);
            assert_eq!(a.transition, b.transition);
            assert_eq!(a.emission, b.emission);
        }
        _ => panic!("model kind changed"),
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn gaussian_model_round_trips() {
    let model = Model::Gaussian(
        GaussianHmm::new(
            vec![0.5, 0.5],
            vec![vec![0.9, 0.1], vec![0.2, 0.8]],
            vec![vec![0.0, 1.0], vec![-2.0, 3.0]],
            vec![vec![1.0, 0.5], vec![2.0, 1.5]],
        )
        .unwrap(),
    );
    let path = path("gaussian");
    save_model(&path, &model).unwrap();
    let loaded = load_model(&path).unwrap();
    match (&model, &loaded) {
        (Model::Gaussian(a), Model::Gaussian(b)) => {
            assert_eq!(a.initial, b.initial);
            assert_eq!(a.transition, b.transition);
            assert_eq!(a.means, b.means);
            assert_eq!(a.variances, b.variances);
        }
        _ => panic!("model kind changed"),
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn malformed_models_are_rejected() {
    let path = path("bad");
    std::fs::write(&path, "markov-chimera model v1\nkind discrete\nstates 2\n").unwrap();
    assert!(load_model(&path).is_err());
    let _ = std::fs::remove_file(path);
}
