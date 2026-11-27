// SPDX-License-Identifier: MIT
//! Expectation-maximization (Baum-Welch) training.

use crate::hmm::{normalize_matrix, normalize_rows, Model, Observation};
use crate::inference::{expected_transitions, forward, posterior};
use crate::{Error, Result};

/// Knobs for Baum-Welch.
#[derive(Clone, Debug)]
pub struct BaumWelchConfig {
    pub iterations: usize,
    pub tolerance: f64,
    pub smoothing: f64,
    pub variance_floor: f64,
}

impl Default for BaumWelchConfig {
    fn default() -> Self {
        Self {
            iterations: 50,
            tolerance: 1e-9,
            smoothing: 1e-6,
            variance_floor: 1e-6,
        }
    }
}

fn validate_config(config: &BaumWelchConfig) -> Result<()> {
    if config.iterations == 0 {
        return Err(Error::input("iterations must be positive"));
    }
    if !config.tolerance.is_finite() || config.tolerance < 0.0 {
        return Err(Error::input("tolerance must be finite and non-negative"));
    }
    if !config.smoothing.is_finite() || config.smoothing < 0.0 {
        return Err(Error::input("smoothing must be finite and non-negative"));
    }
    if !config.variance_floor.is_finite() || config.variance_floor <= 0.0 {
        return Err(Error::input("variance_floor must be positive and finite"));
    }
    Ok(())
}

fn total_log_likelihood(model: &Model, sequences: &[Vec<Observation>]) -> Result<f64> {
    let mut total = 0.0;
    for sequence in sequences {
        total += forward(model, sequence)?.log_likelihood;
    }
    Ok(total)
}

/// Runs Baum-Welch in place and returns the log-likelihood after each
/// iteration. The likelihood is measured on the training sequences.
pub fn baum_welch(
    model: &mut Model,
    sequences: &[Vec<Observation>],
    config: &BaumWelchConfig,
) -> Result<Vec<f64>> {
    validate_config(config)?;
    model.validate()?;
    if sequences.is_empty() {
        return Err(Error::input("Baum-Welch needs at least one sequence"));
    }
    if sequences.iter().any(Vec::is_empty) {
        return Err(Error::input("sequences must not be empty"));
    }
    let mut previous = total_log_likelihood(model, sequences)?;
    if !previous.is_finite() {
        return Err(Error::input("initial parameters cannot explain the data"));
    }
    let mut history = Vec::with_capacity(config.iterations);

    for _ in 0..config.iterations {
        let snapshot = model.clone();
        match model {
            Model::Discrete(discrete) => {
                let states = discrete.states();
                let symbols = discrete.symbols();
                let mut initial_counts = vec![0.0f64; states];
                let mut transition_counts = vec![vec![0.0f64; states]; states];
                let mut emission_counts = vec![vec![0.0f64; symbols]; states];

                for sequence in sequences {
                    let posterior = posterior(&snapshot, sequence)?;
                    let xi = expected_transitions(&snapshot, sequence, &posterior)?;
                    for state in 0..states {
                        initial_counts[state] += posterior.gamma[0][state];
                    }
                    for time in 0..xi.len() {
                        for from in 0..states {
                            for to in 0..states {
                                transition_counts[from][to] += xi[time][from][to];
                            }
                        }
                    }
                    for (time, observation) in sequence.iter().enumerate() {
                        let symbol = match observation {
                            Observation::Discrete(symbol) => *symbol,
                            Observation::Gaussian(_) => {
                                return Err(Error::input(
                                    "discrete model received vector observations",
                                ))
                            }
                        };
                        if symbol >= symbols {
                            return Err(Error::input("symbol is out of range"));
                        }
                        for state in 0..states {
                            emission_counts[state][symbol] += posterior.gamma[time][state];
                        }
                    }
                }

                for count in &mut initial_counts {
                    *count += config.smoothing;
                }
                normalize_rows(&mut initial_counts)?;
                for row in &mut transition_counts {
                    for count in row.iter_mut() {
                        *count += config.smoothing;
                    }
                }
                normalize_matrix(&mut transition_counts)?;
                for row in &mut emission_counts {
                    for count in row.iter_mut() {
                        *count += config.smoothing;
                    }
                }
                normalize_matrix(&mut emission_counts)?;
                discrete.initial = initial_counts;
                discrete.transition = transition_counts;
                discrete.emission = emission_counts;
            }
            Model::Gaussian(gaussian) => {
                let states = gaussian.states();
                let dims = gaussian.dims();
                let mut initial_counts = vec![0.0f64; states];
                let mut transition_counts = vec![vec![0.0f64; states]; states];
                let mut sums = vec![vec![0.0f64; dims]; states];
                let mut sum_squares = vec![vec![0.0f64; dims]; states];
                let mut weights = vec![0.0f64; states];

                for sequence in sequences {
                    let posterior = posterior(&snapshot, sequence)?;
                    let xi = expected_transitions(&snapshot, sequence, &posterior)?;
                    for state in 0..states {
                        initial_counts[state] += posterior.gamma[0][state];
                    }
                    for time in 0..xi.len() {
                        for from in 0..states {
                            for to in 0..states {
                                transition_counts[from][to] += xi[time][from][to];
                            }
                        }
                    }
                    for (time, observation) in sequence.iter().enumerate() {
                        let values = match observation {
                            Observation::Gaussian(values) => values,
                            Observation::Discrete(_) => {
                                return Err(Error::input(
                                    "gaussian model received discrete observations",
                                ))
                            }
                        };
                        if values.len() != dims {
                            return Err(Error::shape("observation dimension mismatch"));
                        }
                        for state in 0..states {
                            let weight = posterior.gamma[time][state];
                            weights[state] += weight;
                            for dim in 0..dims {
                                sums[state][dim] += weight * values[dim];
                                sum_squares[state][dim] += weight * values[dim] * values[dim];
                            }
                        }
                    }
                }

                for count in &mut initial_counts {
                    *count += config.smoothing;
                }
                normalize_rows(&mut initial_counts)?;
                for row in &mut transition_counts {
                    for count in row.iter_mut() {
                        *count += config.smoothing;
                    }
                }
                normalize_matrix(&mut transition_counts)?;
                for state in 0..states {
                    if weights[state] > 0.0 {
                        for dim in 0..dims {
                            let mean = sums[state][dim] / weights[state];
                            let variance =
                                sum_squares[state][dim] / weights[state] - mean * mean;
                            gaussian.means[state][dim] = mean;
                            gaussian.variances[state][dim] =
                                variance.max(config.variance_floor);
                        }
                    }
                }
                gaussian.initial = initial_counts;
                gaussian.transition = transition_counts;
            }
        }

        let current = total_log_likelihood(model, sequences)?;
        history.push(current);
        if current - previous <= config.tolerance {
            break;
        }
        previous = current;
    }
    Ok(history)
}

/// Supervised discrete training convenience wrapper.
pub fn supervised_discrete(
    sequences: &[(Vec<usize>, Vec<usize>)],
    states: usize,
    symbols: usize,
    smoothing: f64,
) -> Result<Model> {
    Ok(Model::Discrete(crate::hmm::DiscreteHmm::supervised(
        sequences, states, symbols, smoothing,
    )?))
}

/// Supervised Gaussian training convenience wrapper.
pub fn supervised_gaussian(
    sequences: &[(Vec<Vec<f64>>, Vec<usize>)],
    states: usize,
    dims: usize,
    variance_floor: f64,
) -> Result<Model> {
    Ok(Model::Gaussian(crate::hmm::GaussianHmm::supervised(
        sequences,
        states,
        dims,
        variance_floor,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmm::{DiscreteHmm, GaussianHmm};
    use crate::rng::Rng;

    #[test]
    fn discrete_likelihood_improves() {
        let mut rng = Rng::seeded(42);
        let truth = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
        let mut sequences = Vec::new();
        for _ in 0..8 {
            let (_, observations) = truth.sample(40, &mut rng).unwrap();
            sequences.push(observations);
        }
        let mut model = Model::Discrete(DiscreteHmm::random(2, 3, &mut rng).unwrap());
        let before = total_log_likelihood(&model, &sequences).unwrap();
        let history = baum_welch(&mut model, &sequences, &BaumWelchConfig::default()).unwrap();
        assert!(!history.is_empty());
        assert!(history.last().unwrap() > &before);
        for pair in history.windows(2) {
            assert!(pair[1] + 1e-6 >= pair[0]);
        }
    }

    #[test]
    fn gaussian_likelihood_improves() {
        let mut rng = Rng::seeded(7);
        let truth = Model::Gaussian(GaussianHmm::random(2, 2, &mut rng).unwrap());
        let mut sequences = Vec::new();
        for _ in 0..6 {
            let (_, observations) = truth.sample(30, &mut rng).unwrap();
            sequences.push(observations);
        }
        let mut model = Model::Gaussian(GaussianHmm::random(2, 2, &mut rng).unwrap());
        let before = total_log_likelihood(&model, &sequences).unwrap();
        let history = baum_welch(&mut model, &sequences, &BaumWelchConfig::default()).unwrap();
        assert!(!history.is_empty());
        assert!(history.last().unwrap() > &before);
    }

    #[test]
    fn supervised_wrappers_validate_ranges() {
        assert!(supervised_discrete(&[(vec![0, 1], vec![0, 2])], 2, 2, 0.0).is_err());
        assert!(supervised_gaussian(&[(vec![vec![0.0]], vec![2])], 2, 1, 1e-6).is_err());
    }
}
