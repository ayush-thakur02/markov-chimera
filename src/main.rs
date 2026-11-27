// SPDX-License-Identifier: MIT
//! Command-line experiments and model utilities.

use std::collections::HashMap;
use std::path::Path;

use markov_chimera::em::{baum_welch, BaumWelchConfig};
use markov_chimera::hmm::{DiscreteHmm, GaussianHmm, Model, Observation};
use markov_chimera::inference::{forward, viterbi};
use markov_chimera::io::{load_model, save_model};
use markov_chimera::rng::Rng;
use markov_chimera::Result;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let options = parse_options(&args[2..]);
    match args[1].as_str() {
        "train-discrete" => train_discrete(&options),
        "train-gaussian" => train_gaussian(&options),
        "decode" => decode(&options),
        "score" => score(&options),
        "sample" => sample(&options),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(markov_chimera::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn train_discrete(options: &HashMap<String, String>) -> Result<()> {
    let states = usize_option(options, "--states", 3)?;
    let symbols = usize_option(options, "--symbols", 4)?;
    let samples = usize_option(options, "--samples", 8)?;
    let length = usize_option(options, "--length", 40)?;
    let iterations = usize_option(options, "--iterations", 25)?;
    let seed = u64_option(options, "--seed", 42)?;
    let tolerance = f64_option(options, "--tolerance", 1e-9)?;
    let smoothing = f64_option(options, "--smoothing", 1e-6)?;
    validate_training_inputs(states, samples, length, iterations)?;

    let mut rng = Rng::seeded(seed);
    let truth = Model::Discrete(DiscreteHmm::random(states, symbols, &mut rng)?);
    let mut sequences = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (_, observations) = truth.sample(length, &mut rng)?;
        sequences.push(observations);
    }
    let mut model = Model::Discrete(DiscreteHmm::random(states, symbols, &mut rng)?);
    let before = total_log_likelihood(&model, &sequences)?;
    let config = BaumWelchConfig {
        iterations,
        tolerance,
        smoothing,
        variance_floor: 1e-6,
    };
    let history = baum_welch(&mut model, &sequences, &config)?;

    println!(
        "command=train-discrete states={states} symbols={symbols} samples={samples} length={length}"
    );
    println!("initial_loglik={before:.6}");
    print_history(&history);
    if let Some(path) = options.get("--out") {
        save_model(Path::new(path.as_str()), &model)?;
        println!("saved={path}");
    }
    Ok(())
}

fn train_gaussian(options: &HashMap<String, String>) -> Result<()> {
    let states = usize_option(options, "--states", 2)?;
    let dims = usize_option(options, "--dims", 2)?;
    let samples = usize_option(options, "--samples", 6)?;
    let length = usize_option(options, "--length", 30)?;
    let iterations = usize_option(options, "--iterations", 25)?;
    let seed = u64_option(options, "--seed", 7)?;
    let tolerance = f64_option(options, "--tolerance", 1e-9)?;
    let smoothing = f64_option(options, "--smoothing", 1e-6)?;
    validate_training_inputs(states, samples, length, iterations)?;

    let mut rng = Rng::seeded(seed);
    let truth = Model::Gaussian(GaussianHmm::random(states, dims, &mut rng)?);
    let mut sequences = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (_, observations) = truth.sample(length, &mut rng)?;
        sequences.push(observations);
    }
    let mut model = Model::Gaussian(GaussianHmm::random(states, dims, &mut rng)?);
    let before = total_log_likelihood(&model, &sequences)?;
    let config = BaumWelchConfig {
        iterations,
        tolerance,
        smoothing,
        variance_floor: 1e-6,
    };
    let history = baum_welch(&mut model, &sequences, &config)?;

    println!(
        "command=train-gaussian states={states} dims={dims} samples={samples} length={length}"
    );
    println!("initial_loglik={before:.6}");
    print_history(&history);
    if let Some(path) = options.get("--out") {
        save_model(Path::new(path.as_str()), &model)?;
        println!("saved={path}");
    }
    Ok(())
}

fn decode(options: &HashMap<String, String>) -> Result<()> {
    let model = load_required_model(options)?;
    let raw = required_sequence(options)?;
    let observations = parse_sequence(model.kind(), raw)?;
    let result = viterbi(&model, &observations)?;
    println!("path={:?}", result.path);
    println!("log_probability={:.6}", result.log_probability);
    Ok(())
}

fn score(options: &HashMap<String, String>) -> Result<()> {
    let model = load_required_model(options)?;
    let raw = required_sequence(options)?;
    let observations = parse_sequence(model.kind(), raw)?;
    let result = forward(&model, &observations)?;
    println!("log_likelihood={:.6}", result.log_likelihood);
    println!("likelihood={:.6e}", result.log_likelihood.exp());
    Ok(())
}

fn sample(options: &HashMap<String, String>) -> Result<()> {
    let model = load_required_model(options)?;
    let length = usize_option(options, "--length", 20)?;
    let seed = u64_option(options, "--seed", 42)?;
    let mut rng = Rng::seeded(seed);
    let (states, observations) = model.sample(length, &mut rng)?;
    println!("states={states:?}");
    print!("observations=");
    for (index, observation) in observations.iter().enumerate() {
        if index > 0 {
            print!(" ");
        }
        match observation {
            Observation::Discrete(symbol) => print!("{symbol}"),
            Observation::Gaussian(values) => {
                print!("[");
                for (dim, value) in values.iter().enumerate() {
                    if dim > 0 {
                        print!(",");
                    }
                    print!("{value:.4}");
                }
                print!("]");
            }
        }
    }
    println!();
    Ok(())
}

fn total_log_likelihood(model: &Model, sequences: &[Vec<Observation>]) -> Result<f64> {
    let mut total = 0.0;
    for sequence in sequences {
        total += forward(model, sequence)?.log_likelihood;
    }
    Ok(total)
}

fn print_history(history: &[f64]) {
    if let Some(first) = history.first() {
        println!("first_iteration_loglik={first:.6}");
    }
    if let Some(last) = history.last() {
        println!("final_loglik={last:.6}");
    }
    println!("iterations_completed={}", history.len());
}

fn validate_training_inputs(
    states: usize,
    samples: usize,
    length: usize,
    iterations: usize,
) -> Result<()> {
    if states == 0 || samples == 0 || length == 0 || iterations == 0 {
        return Err(markov_chimera::Error::input(
            "states, samples, length, and iterations must be positive",
        ));
    }
    Ok(())
}

fn load_required_model(options: &HashMap<String, String>) -> Result<Model> {
    let path = options
        .get("--model")
        .ok_or_else(|| markov_chimera::Error::input("--model PATH is required"))?;
    load_model(Path::new(path.as_str()))
}

fn required_sequence(options: &HashMap<String, String>) -> Result<&String> {
    options
        .get("--sequence")
        .ok_or_else(|| markov_chimera::Error::input("--sequence is required"))
}

fn parse_sequence(kind: &str, raw: &str) -> Result<Vec<Observation>> {
    match kind {
        "discrete" => raw
            .split_whitespace()
            .map(|token| {
                token
                    .parse::<usize>()
                    .map(Observation::Discrete)
                    .map_err(|_| markov_chimera::Error::input("discrete symbols must be integers"))
            })
            .collect(),
        "gaussian" => {
            let mut observations = Vec::new();
            for chunk in raw.split(';') {
                let chunk = chunk.trim();
                if chunk.is_empty() {
                    continue;
                }
                let values = chunk
                    .split(|character: char| character == ',' || character.is_whitespace())
                    .filter(|token| !token.is_empty())
                    .map(|token| {
                        token.parse::<f64>().map_err(|_| {
                            markov_chimera::Error::input("gaussian observations must be numeric")
                        })
                    })
                    .collect::<Result<Vec<f64>>>()?;
                observations.push(Observation::Gaussian(values));
            }
            Ok(observations)
        }
        other => Err(markov_chimera::Error::input(format!(
            "unknown model kind {other:?}"
        ))),
    }
}

fn parse_options(args: &[String]) -> HashMap<String, String> {
    let mut options = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        if args[index].starts_with("--") && index + 1 < args.len() {
            options.insert(args[index].clone(), args[index + 1].clone());
            index += 2;
        } else {
            index += 1;
        }
    }
    options
}

fn usize_option(
    options: &HashMap<String, String>,
    name: &str,
    default: usize,
) -> Result<usize> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| markov_chimera::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn u64_option(options: &HashMap<String, String>, name: &str, default: u64) -> Result<u64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| markov_chimera::Error::input(format!("{name} must be an integer"))),
        None => Ok(default),
    }
}

fn f64_option(options: &HashMap<String, String>, name: &str, default: f64) -> Result<f64> {
    match options.get(name) {
        Some(value) => value
            .parse()
            .map_err(|_| markov_chimera::Error::input(format!("{name} must be numeric"))),
        None => Ok(default),
    }
}

fn print_usage() {
    println!(
        "\
markov-chimera — hidden Markov models for sequence labeling

USAGE:
  markov-chimera <command> [options]

COMMANDS:
  train-discrete   Fit a discrete HMM with Baum-Welch on synthetic data
  train-gaussian   Fit a diagonal-Gaussian HMM on synthetic data
  decode           Viterbi path for a sequence
  score            Forward log-likelihood for a sequence
  sample           Sample states and observations from a saved model
  help             Show this message

TRAINING OPTIONS:
  --states N       Number of hidden states
  --symbols N      Discrete alphabet size
  --dims N         Gaussian observation dimensions
  --samples N      Number of training sequences
  --length N       Sequence length
  --iterations N   Baum-Welch iterations
  --smoothing F    Additive smoothing
  --tolerance F    Likelihood convergence tolerance
  --seed N         Deterministic seed
  --out PATH       Save the fitted model

MODEL OPTIONS:
  --model PATH     Model file for decode, score, or sample
  --sequence TEXT  Discrete: space-separated integers
                   Gaussian: semicolon-separated vectors, e.g. \"1,2;3,4\"

EXAMPLES:
  markov-chimera train-discrete --states 3 --symbols 4 --samples 8 --length 40 --out hmm.txt
  markov-chimera decode --model hmm.txt --sequence \"0 1 2 3\"
  markov-chimera sample --model hmm.txt --length 12 --seed 3"
    );
}
