//! `dashu-fuzz` — a dev-only PyO3 binding that exposes dashu-extras crates to Python for
//! fuzz-cross-checking against `python-flint` (FLINT 3.x, which absorbed Arb).
//!
//! This crate is **never published** (version `0.0.0`, `publish = false`) and is not a dependency
//! of any shipped crate; it is the repo-wide fuzz oracle infrastructure. Each dashu-extras crate
//! gets one `*_py.rs` module here (`ball_py.rs`/`poly_py.rs`/`algebraic_py.rs` now; more later),
//! and the shared oracle helpers in `tests/_oracle.py` are reused across all of them.
//!
//! Build & run: `cd fuzz && maturin develop && pytest tests/`.

mod algebraic_py;
mod ball_py;
mod cball_py;
mod convert;
mod ntheory_py;
mod poly_py;
mod quadratic_py;

use pyo3::prelude::*;

#[pymodule]
fn dashu_fuzz(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<algebraic_py::PyRealAlgebraic>()?;
    m.add_class::<algebraic_py::PyComplexAlgebraic>()?;
    m.add_class::<ball_py::PyBall>()?;
    m.add_class::<cball_py::PyCBall>()?;
    m.add_class::<poly_py::PyIntPoly>()?;
    m.add_class::<quadratic_py::PyQuadraticSurd>()?;
    m.add_class::<quadratic_py::PyGaussianInt>()?;
    m.add_class::<quadratic_py::PyComplexSurd>()?;
    m.add_class::<quadratic_py::PyQuadraticForm>()?;
    m.add_function(pyo3::wrap_pyfunction!(quadratic_py::parse_cf, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(quadratic_py::gaussian_factor, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(quadratic_py::surd_field_of, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(quadratic_py::forms_reduced, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::is_probable_prime, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::factor, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::factor_td, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::factor_rho, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::factor_siqs, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ntheory_py::squarefree_part, m)?)?;
    Ok(())
}
