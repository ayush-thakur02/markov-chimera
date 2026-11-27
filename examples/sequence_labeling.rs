// SPDX-License-Identifier: MIT
//! Train a tiny HMM, sample from it, and decode the sample.

use markov_chimera::hmm::{DiscreteHmm, Model};
use markov_chimera::inference::{forward, viterbi};
use markov_chimera::rng::Rng;

fn main() -> markov_chimera::Result<()> {
    let mut rng = Rng::seeded(42);
    let model = Model::Discrete(DiscreteHmm::new(
        vec![0.6, 0.4],
        vec![vec![0.9, 0.1], vec![0.2, 0.8]],
        vec![vec![0.8, 0.2], vec![0.1, 0.9]],
    )?);
    let (hidden, observations) = model.sample(12, &mut rng)?;
    let score = forward(&model, &observations)?;
    let decoded = viterbi(&model, &observations)?;

    println!("hidden_states={hidden:?}");
    println!("observations={observations:?}");
    println!("log_likelihood={:.6}", score.log_likelihood);
    println!("viterbi_path={:?}", decoded.path);
    println!("viterbi_log_probability={:.6}", decoded.log_probability);
    Ok(())
}
