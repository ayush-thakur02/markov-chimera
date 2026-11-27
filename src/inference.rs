// SPDX-License-Identifier: MIT
//! Log-space inference algorithms for both HMM families.

use crate::hmm::{Model, Observation};
use crate::{Error, Result};

/// Output of the forward recursion.
#[derive(Clone, Debug)]
pub struct Forward {
    pub log_alpha: Vec<Vec<f64>>,
    pub log_likelihood: f64,
}

/// Posterior marginals and the intermediate quantities used by training.
#[derive(Clone, Debug)]
pub struct Posterior {
    pub log_alpha: Vec<Vec<f64>>,
    pub log_beta: Vec<Vec<f64>>,
    pub gamma: Vec<Vec<f64>>,
    pub log_likelihood: f64,
}

/// Viterbi path and its joint log-probability.
#[derive(Clone, Debug)]
pub struct Viterbi {
    pub path: Vec<usize>,
    pub log_probability: f64,
}

pub fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() {
        return maximum;
    }
    let sum: f64 = values.iter().map(|value| (value - maximum).exp()).sum();
    maximum + sum.ln()
}

fn safe_ln(value: f64) -> f64 {
    if value <= 0.0 {
        f64::NEG_INFINITY
    } else {
        value.ln()
    }
}

fn validate_sequence(model: &Model, observations: &[Observation]) -> Result<()> {
    model.validate()?;
    if observations.is_empty() {
        return Err(Error::input("observation sequence must not be empty"));
    }
    for observation in observations {
        match observation {
            Observation::Discrete(symbol) => {
                if let Model::Discrete(model) = model {
                    if *symbol >= model.symbols() {
                        return Err(Error::input("observation symbol is out of range"));
                    }
                } else {
                    return Err(Error::input(
                        "gaussian model cannot score discrete observations",
                    ));
                }
            }
            Observation::Gaussian(values) => {
                if let Model::Gaussian(model) = model {
                    if values.len() != model.dims() {
                        return Err(Error::shape("observation dimension mismatch"));
                    }
                } else {
                    return Err(Error::input(
                        "discrete model cannot score vector observations",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Forward recursion in log space.
pub fn forward(model: &Model, observations: &[Observation]) -> Result<Forward> {
    validate_sequence(model, observations)?;
    let states = model.states();
    let length = observations.len();
    let initial = model.initial();
    let transition = model.transition();
    let mut log_alpha = vec![vec![f64::NEG_INFINITY; states]; length];

    for state in 0..states {
        log_alpha[0][state] =
            safe_ln(initial[state]) + model.log_emission(state, &observations[0])?;
    }
    for time in 1..length {
        for state in 0..states {
            let mut terms = Vec::with_capacity(states);
            for previous in 0..states {
                terms.push(log_alpha[time - 1][previous] + safe_ln(transition[previous][state]));
            }
            log_alpha[time][state] =
                log_sum_exp(&terms) + model.log_emission(state, &observations[time])?;
        }
    }
    let log_likelihood = log_sum_exp(&log_alpha[length - 1]);
    if !log_likelihood.is_finite() {
        return Err(Error::input("observation sequence has zero probability"));
    }
    Ok(Forward {
        log_alpha,
        log_likelihood,
    })
}

/// Backward recursion in log space. `beta[T-1] = 0`.
pub fn backward(model: &Model, observations: &[Observation]) -> Result<Vec<Vec<f64>>> {
    validate_sequence(model, observations)?;
    let states = model.states();
    let length = observations.len();
    let transition = model.transition();
    let mut log_beta = vec![vec![0.0; states]; length];
    for time in (0..length.saturating_sub(1)).rev() {
        for state in 0..states {
            let mut terms = Vec::with_capacity(states);
            for next in 0..states {
                terms.push(
                    safe_ln(transition[state][next])
                        + model.log_emission(next, &observations[time + 1])?
                        + log_beta[time + 1][next],
                );
            }
            log_beta[time][state] = log_sum_exp(&terms);
        }
    }
    Ok(log_beta)
}

/// Posterior marginals `gamma[t][state]`.
pub fn posterior(model: &Model, observations: &[Observation]) -> Result<Posterior> {
    let forward_result = forward(model, observations)?;
    let log_beta = backward(model, observations)?;
    let states = model.states();
    let length = observations.len();
    let log_likelihood = forward_result.log_likelihood;
    let mut gamma = vec![vec![0.0; states]; length];
    for time in 0..length {
        let mut row_sum = 0.0;
        for state in 0..states {
            let value = forward_result.log_alpha[time][state] + log_beta[time][state]
                - log_likelihood;
            gamma[time][state] = value.exp();
            row_sum += gamma[time][state];
        }
        if !row_sum.is_finite() || row_sum <= 0.0 {
            return Err(Error::input("posterior marginals underflowed"));
        }
        for state in 0..states {
            gamma[time][state] /= row_sum;
        }
    }
    Ok(Posterior {
        log_alpha: forward_result.log_alpha,
        log_beta,
        gamma,
        log_likelihood,
    })
}

/// Joint posterior probabilities of consecutive state pairs.
pub fn expected_transitions(
    model: &Model,
    observations: &[Observation],
    posterior: &Posterior,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let states = model.states();
    let length = observations.len();
    if length < 2 {
        return Ok(Vec::new());
    }
    let transition = model.transition();
    let mut xi = vec![vec![vec![0.0; states]; states]; length - 1];
    for time in 0..length - 1 {
        let mut total = 0.0;
        for state in 0..states {
            for next in 0..states {
                let log_value = posterior.log_alpha[time][state]
                    + safe_ln(transition[state][next])
                    + model.log_emission(next, &observations[time + 1])?
                    + posterior.log_beta[time + 1][next]
                    - posterior.log_likelihood;
                let value = log_value.exp();
                xi[time][state][next] = value;
                total += value;
            }
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(Error::input("transition posteriors underflowed"));
        }
        for state in 0..states {
            for next in 0..states {
                xi[time][state][next] /= total;
            }
        }
    }
    Ok(xi)
}

/// Viterbi most-likely state path.
pub fn viterbi(model: &Model, observations: &[Observation]) -> Result<Viterbi> {
    validate_sequence(model, observations)?;
    let states = model.states();
    let length = observations.len();
    let transition = model.transition();
    let mut delta = vec![vec![f64::NEG_INFINITY; states]; length];
    let mut backpointer = vec![vec![0usize; states]; length];

    for state in 0..states {
        delta[0][state] =
            safe_ln(model.initial()[state]) + model.log_emission(state, &observations[0])?;
    }
    for time in 1..length {
        for state in 0..states {
            let mut best_state = 0usize;
            let mut best = f64::NEG_INFINITY;
            for previous in 0..states {
                let candidate = delta[time - 1][previous] + safe_ln(transition[previous][state]);
                if candidate > best {
                    best = candidate;
                    best_state = previous;
                }
            }
            delta[time][state] = best + model.log_emission(state, &observations[time])?;
            backpointer[time][state] = best_state;
        }
    }

    let mut best_state = 0usize;
    let mut log_probability = f64::NEG_INFINITY;
    for state in 0..states {
        if delta[length - 1][state] > log_probability {
            log_probability = delta[length - 1][state];
            best_state = state;
        }
    }
    if !log_probability.is_finite() {
        return Err(Error::input("no Viterbi path has non-zero probability"));
    }
    let mut path = vec![0usize; length];
    path[length - 1] = best_state;
    for time in (0..length - 1).rev() {
        path[time] = backpointer[time + 1][path[time + 1]];
    }
    Ok(Viterbi {
        path,
        log_probability,
    })
}

/// Scaled forward recursion used to cross-check the log-space likelihood.
/// Returns the total likelihood and the row-normalized alpha table.
pub fn scaled_forward(model: &Model, observations: &[Observation]) -> Result<(f64, Vec<Vec<f64>>)> {
    validate_sequence(model, observations)?;
    let states = model.states();
    let length = observations.len();
    let transition = model.transition();
    let mut alpha = vec![vec![0.0; states]; length];
    let mut likelihood = 1.0;

    for state in 0..states {
        alpha[0][state] = model.initial()[state]
            * model.log_emission(state, &observations[0])?.exp();
    }
    let mut scale: f64 = alpha[0].iter().sum();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::input("scaled forward underflowed"));
    }
    for value in &mut alpha[0] {
        *value /= scale;
    }
    likelihood *= scale;

    for time in 1..length {
        for state in 0..states {
            let mut total = 0.0;
            for previous in 0..states {
                total += alpha[time - 1][previous]
                    * transition[previous][state]
                    * model.log_emission(state, &observations[time])?.exp();
            }
            alpha[time][state] = total;
        }
        scale = alpha[time].iter().sum();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::input("scaled forward underflowed"));
        }
        for value in &mut alpha[time] {
            *value /= scale;
        }
        likelihood *= scale;
    }
    Ok((likelihood, alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmm::DiscreteHmm;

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
    fn forward_matches_brute_force() {
        let model = tiny_model();
        let observations = vec![
            Observation::Discrete(0),
            Observation::Discrete(1),
            Observation::Discrete(0),
        ];
        let result = forward(&model, &observations).unwrap();
        let mut brute = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    brute += model.initial()[a]
                        * model.transition()[a][b]
                        * model.transition()[b][c]
                        * model.log_emission(a, &observations[0]).unwrap().exp()
                        * model.log_emission(b, &observations[1]).unwrap().exp()
                        * model.log_emission(c, &observations[2]).unwrap().exp();
                }
            }
        }
        assert!((result.log_likelihood.exp() - brute).abs() < 1e-10);
    }

    #[test]
    fn scaled_and_log_likelihood_agree() {
        let model = tiny_model();
        let observations = vec![
            Observation::Discrete(1),
            Observation::Discrete(1),
            Observation::Discrete(0),
            Observation::Discrete(1),
        ];
        let log_result = forward(&model, &observations).unwrap();
        let (scaled, _) = scaled_forward(&model, &observations).unwrap();
        assert!((log_result.log_likelihood.exp() - scaled).abs() < 1e-9);
    }

    #[test]
    fn posterior_rows_sum_to_one() {
        let model = tiny_model();
        let observations = vec![Observation::Discrete(0), Observation::Discrete(1)];
        let result = posterior(&model, &observations).unwrap();
        for row in result.gamma {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }
}
