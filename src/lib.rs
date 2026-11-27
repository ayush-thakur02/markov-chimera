// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]
//! A small, dependency-free hidden Markov model toolkit.
//!
//! The crate implements discrete and diagonal-Gaussian HMMs, log-space
//! forward-backward inference, Viterbi decoding, posterior decoding, and
//! Baum-Welch training. Every probability table is validated before use.

pub mod em;
pub mod hmm;
pub mod inference;
pub mod io;
pub mod rng;

use std::fmt;

/// Errors returned by the library.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shape(String),
    InvalidInput(String),
    Io(String),
    Parse(String),
}

impl Error {
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(message) => write!(f, "shape error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Parse(message) => write!(f, "parse error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
