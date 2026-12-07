//! Minimal, fuzz-focused PyO3 binding of `dashu_ntheory` — the oracle surface.
//!
//! Six free functions, each cross-checked against an answer Python derives
//! independently: `is_probable_prime` (the oracle's own primality verdict, through the three
//! tiers), `factor` (the oracle's factorization, prime-for-prime) with its three engines
//! exposed on their own — `factor_td`, `factor_rho`, `factor_siqs` — and `squarefree_part`
//! (the oracle's squarefree regrouping). Every input is taken by absolute value.
//! See `tests/test_ntheory_oracle.py`.

use dashu_base::UnsignedAbs;
use dashu_int::{IBig, UBig};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;

use crate::convert::{convert_from_ibig, parse_to_ibig};

/// The canonical factorization as `[(prime, exponent), …]`, primes ascending, by `engine`.
/// Panics on 0 — the fuzz corpus never generates it.
fn factorize(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
    engine: fn(&UBig) -> Vec<(UBig, u32)>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    let prime = |p: &UBig, py: Python<'_>| -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        convert_from_ibig(&IBig::from(p.clone()), py)?.into_py_any(py)
    };
    let out: Vec<(pyo3::Py<pyo3::types::PyAny>, u32)> = engine(&parse_to_ibig(n)?.unsigned_abs())
        .iter()
        .map(|(p, e)| Ok((prime(p, py)?, *e)))
        .collect::<PyResult<_>>()?;
    out.into_py_any(py)
}

/// The primality verdict: proven through 64 bits, BPSW beyond.
#[pyfunction]
pub fn is_probable_prime(n: &Bound<'_, pyo3::types::PyAny>) -> PyResult<bool> {
    Ok(dashu_ntheory::is_probable_prime(
        &parse_to_ibig(n)?.unsigned_abs(),
    ))
}

/// The canonical factorization as `[(prime, exponent), …]`, primes ascending. Panics on 0 —
/// the fuzz corpus never generates it.
#[pyfunction]
pub fn factor(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    factorize(py, n, dashu_ntheory::factor)
}

/// `factor` by trial division alone.
#[pyfunction]
pub fn factor_td(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    factorize(py, n, dashu_ntheory::factor_td)
}

/// `factor` with Pollard's rho at every split.
#[pyfunction]
pub fn factor_rho(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    factorize(py, n, dashu_ntheory::factor_rho)
}

/// `factor` with the self-initializing quadratic sieve at every split.
#[pyfunction]
pub fn factor_siqs(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    factorize(py, n, dashu_ntheory::factor_siqs)
}

/// The squarefree decomposition `(d0, f)` with `n = f²·d0` and `d0` squarefree. Panics on
/// 0 — the fuzz corpus never generates it.
#[pyfunction]
pub fn squarefree_part(
    py: Python<'_>,
    n: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    let (d0, f) = dashu_ntheory::squarefree_part(parse_to_ibig(n)?.unsigned_abs());
    (
        convert_from_ibig(&IBig::from(d0), py)?.into_py_any(py)?,
        convert_from_ibig(&IBig::from(f), py)?.into_py_any(py)?,
    )
        .into_py_any(py)
}
