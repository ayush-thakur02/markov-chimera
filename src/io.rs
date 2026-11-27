// SPDX-License-Identifier: MIT
//! Versioned text serialization for discrete and Gaussian HMMs.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Lines, Write};
use std::path::Path;

use crate::hmm::{DiscreteHmm, GaussianHmm, Model};
use crate::{Error, Result};

const HEADER: &str = "markov-chimera model v1";

/// Saves a model in the human-inspectable `markov-chimera model v1` format.
pub fn save_model(path: &Path, model: &Model) -> Result<()> {
    model.validate()?;
    let file = File::create(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{}", HEADER).map_err(io_error)?;
    writeln!(writer, "kind {}", model.kind()).map_err(io_error)?;
    writeln!(writer, "states {}", model.states()).map_err(io_error)?;
    match model {
        Model::Discrete(discrete) => {
            writeln!(writer, "symbols {}", discrete.symbols()).map_err(io_error)?;
        }
        Model::Gaussian(gaussian) => {
            writeln!(writer, "dims {}", gaussian.dims()).map_err(io_error)?;
        }
    }
    write_values(&mut writer, "initial", model.initial())?;
    write_matrix(&mut writer, "transition", model.transition())?;
    match model {
        Model::Discrete(discrete) => {
            write_matrix(&mut writer, "emission", &discrete.emission)?;
        }
        Model::Gaussian(gaussian) => {
            write_matrix(&mut writer, "means", &gaussian.means)?;
            write_matrix(&mut writer, "variances", &gaussian.variances)?;
        }
    }
    writeln!(writer, "end").map_err(io_error)?;
    writer.flush().map_err(io_error)?;
    Ok(())
}

/// Loads a model saved by [`save_model`].
pub fn load_model(path: &Path) -> Result<Model> {
    let file = File::open(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut lines = BufReader::new(file).lines();
    let header = next_line(&mut lines)?;
    if header.trim() != HEADER {
        return Err(Error::Parse(format!("unexpected header {header:?}")));
    }
    let kind_line = next_line(&mut lines)?;
    let kind = kind_line
        .trim()
        .strip_prefix("kind ")
        .ok_or_else(|| Error::Parse("missing kind line".to_string()))?
        .trim()
        .to_string();
    let states = parse_keyed_usize(&next_line(&mut lines)?, "states")?;
    if states == 0 {
        return Err(Error::Parse("states must be positive".to_string()));
    }
    let initial = parse_values(&next_line(&mut lines)?, "initial", states)?;

    match kind.as_str() {
        "discrete" => {
            let symbols = parse_keyed_usize(&next_line(&mut lines)?, "symbols")?;
            if symbols == 0 {
                return Err(Error::Parse("symbols must be positive".to_string()));
            }
            let transition = read_matrix(&mut lines, "transition", states, states)?;
            let emission = read_matrix(&mut lines, "emission", states, symbols)?;
            expect_end(&mut lines)?;
            Ok(Model::Discrete(DiscreteHmm::new(
                initial, transition, emission,
            )?))
        }
        "gaussian" => {
            let dims = parse_keyed_usize(&next_line(&mut lines)?, "dims")?;
            if dims == 0 {
                return Err(Error::Parse("dims must be positive".to_string()));
            }
            let transition = read_matrix(&mut lines, "transition", states, states)?;
            let means = read_matrix(&mut lines, "means", states, dims)?;
            let variances = read_matrix(&mut lines, "variances", states, dims)?;
            expect_end(&mut lines)?;
            Ok(Model::Gaussian(GaussianHmm::new(
                initial, transition, means, variances,
            )?))
        }
        other => Err(Error::Parse(format!("unknown model kind {other:?}"))),
    }
}

fn write_values<W: Write>(writer: &mut W, label: &str, values: &[f64]) -> Result<()> {
    write!(writer, "{label}").map_err(io_error)?;
    for value in values {
        write!(writer, " {value:.17e}").map_err(io_error)?;
    }
    writeln!(writer).map_err(io_error)?;
    Ok(())
}

fn write_matrix<W: Write>(writer: &mut W, label: &str, matrix: &[Vec<f64>]) -> Result<()> {
    let cols = matrix.first().map_or(0, Vec::len);
    writeln!(writer, "{label} {}", matrix.len()).map_err(io_error)?;
    for row in matrix {
        if row.len() != cols {
            return Err(Error::shape("cannot serialize a ragged matrix"));
        }
        write_values(writer, "", row)?;
    }
    Ok(())
}

fn next_line(lines: &mut Lines<BufReader<File>>) -> Result<String> {
    loop {
        match lines.next() {
            Some(Ok(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                return Ok(line);
            }
            Some(Err(error)) => return Err(Error::Io(error.to_string())),
            None => return Err(Error::Parse("unexpected end of model file".to_string())),
        }
    }
}

fn parse_keyed_usize(line: &str, key: &str) -> Result<usize> {
    let value = line
        .trim()
        .strip_prefix(key)
        .ok_or_else(|| Error::Parse(format!("missing {key} line")))?
        .trim();
    value
        .trim_start_matches(' ')
        .parse()
        .map_err(|_| Error::Parse(format!("{key} must be an integer")))
}

fn parse_values(line: &str, key: &str, expected: usize) -> Result<Vec<f64>> {
    let trimmed = line.trim();
    let rest = if key.is_empty() {
        trimmed
    } else {
        trimmed
            .strip_prefix(key)
            .ok_or_else(|| Error::Parse(format!("missing {key} line")))?
            .trim()
    };
    let values: std::result::Result<Vec<f64>, _> =
        rest.split_whitespace().map(str::parse).collect();
    let values = values.map_err(|_| Error::Parse(format!("{key} contains a non-numeric value")))?;
    if values.len() != expected {
        return Err(Error::Parse(format!(
            "{key} has {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn read_matrix(
    lines: &mut Lines<BufReader<File>>,
    key: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let header = next_line(lines)?;
    let declared = parse_keyed_usize(&header, key)?;
    if declared != rows {
        return Err(Error::Parse(format!(
            "{key} declares {declared} rows, expected {rows}"
        )));
    }
    let mut matrix = Vec::with_capacity(rows);
    for row in 0..rows {
        let line = next_line(lines)?;
        matrix.push(parse_values(&line, "", cols).map_err(|error| {
            Error::Parse(format!("{key} row {row} is invalid: {error}"))
        })?);
    }
    Ok(matrix)
}

fn expect_end(lines: &mut Lines<BufReader<File>>) -> Result<()> {
    let line = next_line(lines)?;
    if line.trim() != "end" {
        return Err(Error::Parse("model is missing the end marker".to_string()));
    }
    Ok(())
}

fn io_error(error: std::io::Error) -> Error {
    Error::Io(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{load_model, save_model};
    use crate::hmm::{DiscreteHmm, GaussianHmm, Model};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn path() -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("markov-chimera-{nanos}.model"))
    }

    #[test]
    fn discrete_round_trip() {
        let model = Model::Discrete(
            DiscreteHmm::new(
                vec![0.6, 0.4],
                vec![vec![0.8, 0.2], vec![0.3, 0.7]],
                vec![vec![0.9, 0.1], vec![0.2, 0.8]],
            )
            .unwrap(),
        );
        let path = path();
        save_model(&path, &model).unwrap();
        let loaded = load_model(&path).unwrap();
        match (&model, &loaded) {
            (Model::Discrete(a), Model::Discrete(b)) => {
                assert_eq!(a.initial, b.initial);
                assert_eq!(a.transition, b.transition);
                assert_eq!(a.emission, b.emission);
            }
            _ => panic!("kind changed during round trip"),
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn gaussian_round_trip() {
        let model = Model::Gaussian(
            GaussianHmm::new(
                vec![0.5, 0.5],
                vec![vec![0.9, 0.1], vec![0.2, 0.8]],
                vec![vec![0.0, 1.0], vec![-2.0, 3.0]],
                vec![vec![1.0, 0.5], vec![2.0, 1.5]],
            )
            .unwrap(),
        );
        let path = path();
        save_model(&path, &model).unwrap();
        let loaded = load_model(&path).unwrap();
        match (&model, &loaded) {
            (Model::Gaussian(a), Model::Gaussian(b)) => {
                assert_eq!(a.initial, b.initial);
                assert_eq!(a.transition, b.transition);
                assert_eq!(a.means, b.means);
                assert_eq!(a.variances, b.variances);
            }
            _ => panic!("kind changed during round trip"),
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_bad_header() {
        let path = path();
        std::fs::write(&path, "not a model\n").unwrap();
        assert!(load_model(&path).is_err());
        let _ = std::fs::remove_file(path);
    }
}
