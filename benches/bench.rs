// SPDX-License-Identifier: MIT
//! Dependency-free inference benchmarks.

use std::hint::black_box;
use std::time::Instant;

use markov_chimera::em::{baum_welch, BaumWelchConfig};
use markov_chimera::hmm::{DiscreteHmm, Model};
use markov_chimera::inference::{forward, viterbi};
use markov_chimera::rng::Rng;

fn measure<F>(name: &str, length: usize, states: usize, repetitions: usize, mut operation: F)
where
    F: FnMut(),
{
    for _ in 0..2 {
        operation();
    }
    let mut timings = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let start = Instant::now();
        operation();
        timings.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() * 95 / 100).min(timings.len() - 1)];
    println!("{name},{length},{states},{median:.6},{p95:.6}");
}

fn main() {
    println!("benchmark,length,states,median_ms,p95_ms");
    let mut rng = Rng::seeded(42);
    for &states in &[2usize, 4, 8] {
        let model = Model::Discrete(DiscreteHmm::random(states, 8, &mut rng).unwrap());
        for &length in &[50usize, 200, 800] {
            let observations = model.sample(length, &mut rng).unwrap().1;
            measure("forward", length, states, 5, || {
                black_box(forward(&model, &observations).unwrap());
            });
            measure("viterbi", length, states, 5, || {
                black_box(viterbi(&model, &observations).unwrap());
            });
        }
    }

    for &states in &[2usize, 4] {
        let truth = Model::Discrete(DiscreteHmm::random(states, 6, &mut rng).unwrap());
        let mut sequences = Vec::new();
        for _ in 0..4 {
            sequences.push(truth.sample(80, &mut rng).unwrap().1);
        }
        for &iterations in &[1usize, 5] {
            let model = Model::Discrete(DiscreteHmm::random(states, 6, &mut rng).unwrap());
            let config = BaumWelchConfig {
                iterations,
                ..BaumWelchConfig::default()
            };
            measure("baum_welch_steps", 80, states, 3, || {
                let mut copy = model.clone();
                black_box(baum_welch(&mut copy, &sequences, &config).unwrap());
            });
        }
    }
}
