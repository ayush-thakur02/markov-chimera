// SPDX-License-Identifier: MIT
//! HMM parameter types, validation, random initialization, and sampling.

use crate::rng::Rng;
use crate::{Error, Result};

/// A single observation from either model family.
#[derive(Clone, Debug, PartialEq)]
pub enum Observation {
    Discrete(usize),
    Gaussian(Vec<f64>),
}

/// Discrete-emission hidden Markov model.
#[derive(Clone, Debug)]
pub struct DiscreteHmm {
    pub initial: Vec<f64>,
    pub transition: Vec<Vec<f64>>,
    pub emission: Vec<Vec<f64>>,
}

/// Diagonal-Gaussian-emission hidden Markov model.
#[derive(Clone, Debug)]
pub struct GaussianHmm {
    pub initial: Vec<f64>,
    pub transition: Vec<Vec<f64>>,
    pub means: Vec<Vec<f64>>,
    pub variances: Vec<Vec<f64>>,
}

/// Either model family behind one interface.
#[derive(Clone, Debug)]
pub enum Model {
    Discrete(DiscreteHmm),
    Gaussian(GaussianHmm),
}

fn validate_distribution(values: &[f64], label: &str) -> Result<()> {
    if values.is_empty() {
        return Err(Error::input(format!("{label} must not be empty")));
    }
    let mut sum = 0.0;
    for &value in values {
        if !value.is_finite() || value < 0.0 {
            return Err(Error::input(format!(
                "{label} contains a negative or non-finite probability"
            )));
        }
        sum += value;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(Error::input(format!(
            "{label} probabilities sum to {sum}, expected 1"
        )));
    }
    Ok(())
}

fn validate_matrix(matrix: &[Vec<f64>], rows: usize, cols: usize, label: &str) -> Result<()> {
    if matrix.len() != rows {
        return Err(Error::shape(format!(
            "{label} has {} rows, expected {rows}",
            matrix.len()
        )));
    }
    for row in matrix {
        if row.len() != cols {
            return Err(Error::shape(format!(
                "{label} row has {} columns, expected {cols}",
                row.len()
            )));
        }
        validate_distribution(row, label)?;
    }
    Ok(())
}

impl DiscreteHmm {
    pub fn new(
        initial: Vec<f64>,
        transition: Vec<Vec<f64>>,
        emission: Vec<Vec<f64>>,
    ) -> Result<Self> {
        let model = Self {
            initial,
            transition,
            emission,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn states(&self) -> usize {
        self.initial.len()
    }

    pub fn symbols(&self) -> usize {
        self.emission.first().map_or(0, Vec::len)
    }

    pub fn validate(&self) -> Result<()> {
        let states = self.initial.len();
        if states == 0 {
            return Err(Error::input("model must have at least one state"));
        }
        validate_distribution(&self.initial, "initial distribution")?;
        validate_matrix(&self.transition, states, states, "transition matrix")?;
        let symbols = self.symbols();
        if symbols == 0 {
            return Err(Error::input("emission matrix must have symbols"));
        }
        validate_matrix(&self.emission, states, symbols, "emission matrix")?;
        Ok(())
    }

    /// Random valid parameters, useful as a Baum-Welch starting point.
    pub fn random(states: usize, symbols: usize, rng: &mut Rng) -> Result<Self> {
        if states == 0 || symbols == 0 {
            return Err(Error::input("states and symbols must be positive"));
        }
        let initial = random_distribution(states, rng);
        let transition = (0..states)
            .map(|_| random_distribution(states, rng))
            .collect();
        let emission = (0..states)
            .map(|_| random_distribution(symbols, rng))
            .collect();
        Self::new(initial, transition, emission)
    }

    /// Supervised maximum-likelihood estimates from labeled sequences.
    pub fn supervised(
        sequences: &[(Vec<usize>, Vec<usize>)],
        states: usize,
        symbols: usize,
        smoothing: f64,
    ) -> Result<Self> {
        if sequences.is_empty() {
            return Err(Error::input("supervised training needs sequences"));
        }
        if smoothing < 0.0 || !smoothing.is_finite() {
            return Err(Error::input("smoothing must be finite and non-negative"));
        }
        let mut initial = vec![smoothing; states];
        let mut transition = vec![vec![smoothing; states]; states];
        let mut emission = vec![vec![smoothing; symbols]; states];
        for (observations, hidden) in sequences {
            if observations.len() != hidden.len() || observations.is_empty() {
                return Err(Error::shape(
                    "observations and hidden labels must have equal non-zero length",
                ));
            }
            if hidden[0] >= states {
                return Err(Error::input("hidden state is out of range"));
            }
            initial[hidden[0]] += 1.0;
            for (index, &symbol) in observations.iter().enumerate() {
                let state = hidden[index];
                if state >= states {
                    return Err(Error::input("hidden state is out of range"));
                }
                if symbol >= symbols {
                    return Err(Error::input("symbol is out of range"));
                }
                emission[state][symbol] += 1.0;
                if index + 1 < hidden.len() {
                    let next = hidden[index + 1];
                    if next >= states {
                        return Err(Error::input("hidden state is out of range"));
                    }
                    transition[state][next] += 1.0;
                }
            }
        }
        normalize_rows(&mut initial)?;
        normalize_matrix(&mut transition)?;
        normalize_matrix(&mut emission)?;
        Self::new(initial, transition, emission)
    }
}

impl GaussianHmm {
    pub fn new(
        initial: Vec<f64>,
        transition: Vec<Vec<f64>>,
        means: Vec<Vec<f64>>,
        variances: Vec<Vec<f64>>,
    ) -> Result<Self> {
        let model = Self {
            initial,
            transition,
            means,
            variances,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn states(&self) -> usize {
        self.initial.len()
    }

    pub fn dims(&self) -> usize {
        self.means.first().map_or(0, Vec::len)
    }

    pub fn validate(&self) -> Result<()> {
        let states = self.initial.len();
        if states == 0 {
            return Err(Error::input("model must have at least one state"));
        }
        validate_distribution(&self.initial, "initial distribution")?;
        validate_matrix(&self.transition, states, states, "transition matrix")?;
        let dims = self.dims();
        if dims == 0 {
            return Err(Error::input("means must have at least one dimension"));
        }
        if self.means.len() != states || self.variances.len() != states {
            return Err(Error::shape("means and variances must match state count"));
        }
        for state in 0..states {
            if self.means[state].len() != dims {
                return Err(Error::shape("mean dimension mismatch"));
            }
            if self.variances[state].len() != dims {
                return Err(Error::shape("variance dimension mismatch"));
            }
            for (&mean, &variance) in self.means[state].iter().zip(self.variances[state].iter()) {
                if !mean.is_finite() {
                    return Err(Error::input("means must be finite"));
                }
                if !variance.is_finite() || variance <= 0.0 {
                    return Err(Error::input("variances must be positive and finite"));
                }
            }
        }
        Ok(())
    }

    pub fn random(states: usize, dims: usize, rng: &mut Rng) -> Result<Self> {
        if states == 0 || dims == 0 {
            return Err(Error::input("states and dims must be positive"));
        }
        let initial = random_distribution(states, rng);
        let transition = (0..states)
            .map(|_| random_distribution(states, rng))
            .collect();
        let means = (0..states)
            .map(|_| (0..dims).map(|_| rng.normal() * 2.0).collect())
            .collect();
        let variances = (0..states)
            .map(|_| {
                (0..dims)
                    .map(|_| 0.5 + rng.next_f64())
                    .collect()
            })
            .collect();
        Self::new(initial, transition, means, variances)
    }

    pub fn supervised(
        sequences: &[(Vec<Vec<f64>>, Vec<usize>)],
        states: usize,
        dims: usize,
        variance_floor: f64,
    ) -> Result<Self> {
        if sequences.is_empty() {
            return Err(Error::input("supervised training needs sequences"));
        }
        if variance_floor <= 0.0 || !variance_floor.is_finite() {
            return Err(Error::input("variance_floor must be positive and finite"));
        }
        let mut initial = vec![1e-12; states];
        let mut transition = vec![vec![1e-12; states]; states];
        let mut sums = vec![vec![0.0; dims]; states];
        let mut sum_squares = vec![vec![0.0; dims]; states];
        let mut weights = vec![0.0; states];
        for (observations, hidden) in sequences {
            if observations.len() != hidden.len() || observations.is_empty() {
                return Err(Error::shape(
                    "observations and hidden labels must have equal non-zero length",
                ));
            }
            if hidden[0] >= states {
                return Err(Error::input("hidden state is out of range"));
            }
            initial[hidden[0]] += 1.0;
            for (index, observation) in observations.iter().enumerate() {
                let state = hidden[index];
                if state >= states {
                    return Err(Error::input("hidden state is out of range"));
                }
                if observation.len() != dims || observation.iter().any(|value| !value.is_finite()) {
                    return Err(Error::shape("observation dimension or value is invalid"));
                }
                weights[state] += 1.0;
                for dim in 0..dims {
                    sums[state][dim] += observation[dim];
                    sum_squares[state][dim] += observation[dim] * observation[dim];
                }
                if index + 1 < hidden.len() {
                    let next = hidden[index + 1];
                    if next >= states {
                        return Err(Error::input("hidden state is out of range"));
                    }
                    transition[state][next] += 1.0;
                }
            }
        }
        normalize_rows(&mut initial)?;
        normalize_matrix(&mut transition)?;
        let mut means = vec![vec![0.0; dims]; states];
        let mut variances = vec![vec![variance_floor; dims]; states];
        for state in 0..states {
            if weights[state] > 0.0 {
                for dim in 0..dims {
                    let mean = sums[state][dim] / weights[state];
                    let variance = sum_squares[state][dim] / weights[state] - mean * mean;
                    means[state][dim] = mean;
                    variances[state][dim] = variance.max(variance_floor);
                }
            }
        }
        Self::new(initial, transition, means, variances)
    }
}

impl Model {
    pub fn new_discrete(initial: Vec<f64>, transition: Vec<Vec<f64>>, emission: Vec<Vec<f64>>) -> Result<Self> {
        Ok(Self::Discrete(DiscreteHmm::new(initial, transition, emission)?))
    }

    pub fn new_gaussian(
        initial: Vec<f64>,
        transition: Vec<Vec<f64>>,
        means: Vec<Vec<f64>>,
        variances: Vec<Vec<f64>>,
    ) -> Result<Self> {
        Ok(Self::Gaussian(GaussianHmm::new(
            initial, transition, means, variances,
        )?))
    }

    pub fn states(&self) -> usize {
        match self {
            Self::Discrete(model) => model.states(),
            Self::Gaussian(model) => model.states(),
        }
    }

    pub fn initial(&self) -> &[f64] {
        match self {
            Self::Discrete(model) => &model.initial,
            Self::Gaussian(model) => &model.initial,
        }
    }

    pub fn transition(&self) -> &[Vec<f64>] {
        match self {
            Self::Discrete(model) => &model.transition,
            Self::Gaussian(model) => &model.transition,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Discrete(_) => "discrete",
            Self::Gaussian(_) => "gaussian",
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Discrete(model) => model.validate(),
            Self::Gaussian(model) => model.validate(),
        }
    }

    pub fn log_emission(&self, state: usize, observation: &Observation) -> Result<f64> {
        if state >= self.states() {
            return Err(Error::input("state index is out of range"));
        }
        match (self, observation) {
            (Self::Discrete(model), Observation::Discrete(symbol)) => {
                if *symbol >= model.symbols() {
                    return Err(Error::input("symbol index is out of range"));
                }
                Ok(safe_ln(model.emission[state][*symbol]))
            }
            (Self::Gaussian(model), Observation::Gaussian(values)) => {
                if values.len() != model.dims() {
                    return Err(Error::shape("observation dimension mismatch"));
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(Error::input("observation values must be finite"));
                }
                let mut log_probability = 0.0;
                for dim in 0..model.dims() {
                    let variance = model.variances[state][dim];
                    let difference = values[dim] - model.means[state][dim];
                    log_probability -= 0.5
                        * ((2.0 * std::f64::consts::PI * variance).ln()
                            + difference * difference / variance);
                }
                Ok(log_probability)
            }
            (Self::Discrete(_), Observation::Gaussian(_)) => {
                Err(Error::input("discrete model requires discrete observations"))
            }
            (Self::Gaussian(_), Observation::Discrete(_)) => {
                Err(Error::input("gaussian model requires vector observations"))
            }
        }
    }

    /// Samples a hidden-state path and observations from the model.
    pub fn sample(&self, length: usize, rng: &mut Rng) -> Result<(Vec<usize>, Vec<Observation>)> {
        self.validate()?;
        if length == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut states = Vec::with_capacity(length);
        let mut observations = Vec::with_capacity(length);
        let mut state = rng.sample_index(self.initial());
        for index in 0..length {
            if index > 0 {
                state = rng.sample_index(&self.transition()[state]);
            }
            states.push(state);
            match self {
                Self::Discrete(model) => {
                    let symbol = rng.sample_index(&model.emission[state]);
                    observations.push(Observation::Discrete(symbol));
                }
                Self::Gaussian(model) => {
                    let values = model
                        .means[state]
                        .iter()
                        .zip(model.variances[state].iter())
                        .map(|(&mean, &variance)| mean + variance.sqrt() * rng.normal())
                        .collect();
                    observations.push(Observation::Gaussian(values));
                }
            }
        }
        Ok((states, observations))
    }
}

fn safe_ln(value: f64) -> f64 {
    if value <= 0.0 {
        f64::NEG_INFINITY
    } else {
        value.ln()
    }
}

fn random_distribution(length: usize, rng: &mut Rng) -> Vec<f64> {
    let mut weights: Vec<f64> = (0..length)
        .map(|_| -rng.next_f64().max(f64::MIN_POSITIVE).ln() + 0.05)
        .collect();
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

pub fn normalize_rows(values: &mut [f64]) -> Result<()> {
    let sum: f64 = values.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::input("cannot normalize a distribution with zero mass"));
    }
    for value in values.iter_mut() {
        *value /= sum;
    }
    Ok(())
}

pub fn normalize_matrix(matrix: &mut [Vec<f64>]) -> Result<()> {
    for row in matrix.iter_mut() {
        normalize_rows(row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unnormalized_rows() {
        assert!(DiscreteHmm::new(
            vec![0.5, 0.4],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        )
        .is_err());
    }

    #[test]
    fn supervised_recovers_counts() {
        let sequences = vec![
            (vec![0, 1, 0], vec![0, 1, 0]),
            (vec![1, 1, 0], vec![1, 1, 0]),
        ];
        let model = DiscreteHmm::supervised(&sequences, 2, 2, 0.0).unwrap();
        assert_eq!(model.states(), 2);
        assert_eq!(model.symbols(), 2);
        assert!((model.emission[0][0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sampling_has_requested_length() {
        let mut rng = Rng::seeded(4);
        let model = Model::Discrete(DiscreteHmm::random(3, 4, &mut rng).unwrap());
        let (states, observations) = model.sample(20, &mut rng).unwrap();
        assert_eq!(states.len(), 20);
        assert_eq!(observations.len(), 20);
        assert!(states.iter().all(|state| *state < 3));
    }
}
