//! Exact **real and complex algebraic numbers** for [dashu] — built on [`dashu-poly`]
//! (minimal polynomials, root isolation, exact factorization, Sturm counting) and
//! [`dashu-ball`] (validated numerics).
//!
//! Two concrete types in the `Ball`/`CBall` pair pattern: `RealAlgebraic` — a real
//! root of its primitive irreducible `IntPoly` (the canonical minimal polynomial),
//! pinned down by an exact rational isolating interval; and `ComplexAlgebraic` —
//! a complex root of its canonical minimal polynomial (real coefficients), pinned
//! down by an exact rational-cornered isolating rectangle. Every operation is exact;
//! real values are totally ordered (complex values are not, and the type implements
//! no `Ord`); numeric refinement to any precision is available on demand —
//! interval-Newton on the real side, a validated Krawczyk iteration on the complex
//! side, with ball-validated signs as the real accelerator and a winding-number
//! certificate as the complex one.
//!
//! This crate lives in the standalone [`dashu-extras`] repository (separate from the core
//! dashu workspace) and depends only on the *published* `dashu-*` crates. It requires
//! `std`.
//!
//! # Conventions
//!
//! Powers are signed ([`RealAlgebraic::powi`](number::RealAlgebraic::powi) takes `i64`; a
//! negative exponent is the reciprocal of the positive power); `nth_root`/`sqrt`/`pow_ratio`
//! are `Option`-shaped on the real side (the root may not be real) and total/`Self`-shaped
//! on the complex side (principal branch). "Rational" means ℚ on [`RealAlgebraic`] and ℚ(i)
//! on [`ComplexAlgebraic`] — the complex read-back is spelled `to_gaussian_rational`.
//!
//! # Example
//!
//! The usage surface in one pass (the parity-crate README example, in this crate's
//! spelling):
//!
//! ```
//! use dashu_algebraic::RealAlgebraic as Number;
//!
//! let two = Number::from(2);
//! assert!(two.is_rational());
//!
//! let one_half = two.recip();
//! assert!(one_half.is_rational());
//!
//! // 2^(1/4)
//! let root = two.nth_root(4).unwrap();
//!
//! assert!(root != Number::from(3));
//! assert!(root < Number::from(2));
//! assert!(root > Number::from(1));
//!
//! let sum = &root + &root;
//! let difference = &root - Number::from(47);
//! let product = &root * &one_half;
//! let quotient = &one_half / &root;
//! let remainder = &root % &one_half; // = 2^(1/4) − 1, exact
//!
//! assert!(!root.is_rational());
//! assert_eq!(root.powi(4), two);
//! assert_eq!(sum.minimal_polynomial().to_string(), "x^4 - 32"); // 2·2^(1/4) = 2^(5/4)
//! assert!(difference < Number::zero());
//! assert_eq!(product, root.powi(-3)); // (1/2)·2^(1/4) = 2^(−3/4)
//! assert_eq!(quotient, root.powi(-5)); // (1/2)/2^(1/4) = 2^(−5/4)
//! assert_eq!(quotient.recip(), sum); // 2^(5/4) = 2·2^(1/4)
//! assert_eq!(remainder, &root - Number::from(1));
//!
//! // 30 decimal places, exactly: scale by 10^30, truncate — both exact
//! let scale = Number::from(10).powi(30);
//! let digits = (&root * scale).to_integer_trunc();
//! assert_eq!(
//!     digits.to_string(),
//!     1_18920_71150_02721_06671_74999_70560u128.to_string()
//! );
//!
//! // the minimal polynomial of 2^(1/4) + √2
//! let other_number = &root + two.nth_root(2).unwrap();
//! assert_eq!(
//!     other_number.minimal_polynomial().to_string(),
//!     "x^4 - 4*x^2 - 8*x + 2"
//! );
//!
//! // really big numbers stay exact: (10^11)^20 + 23 = 10^220 + 23
//! let really_big = Number::from(100_000_000_000i64).powi(20) + Number::from(23);
//! assert_eq!(
//!     really_big.to_integer_floor().to_string(),
//!     format!("1{}23", "0".repeat(218)) // 221 digits, exactly
//! );
//! ```
//!

//!
//! # The complex twin
//!
//! ```
//! use dashu_algebraic::ComplexAlgebraic;
//! use dashu_int::IBig;
//! use dashu_poly::IntPoly;
//!
//! // i and its friends: Gaussian rationals are point rectangles with a
//! // degree-≤2 minimal polynomial.
//! let i = ComplexAlgebraic::i();
//! assert_eq!(&i * &i, ComplexAlgebraic::from(-1));
//! assert_eq!(i.recip().to_gaussian_rational(), Some((0.into(), (-1).into())));
//!
//! // The roots of any integer polynomial, in lexicographic (re, im) order:
//! // x² + 2 has the pair ±i√2 — k = 1 is +i√2.
//! let f: IntPoly = [IBig::from(2), IBig::ZERO, IBig::ONE].into_iter().collect();
//! let v = ComplexAlgebraic::root_of(&f, 1).unwrap();
//! assert_eq!(v.minimal_polynomial(), f);
//! assert_eq!(&v * &v, ComplexAlgebraic::from(-2));
//! assert_eq!(v.im().minimal_polynomial().to_string(), "x^2 - 2"); // √2
//! assert_eq!(v.to_string_prec(6), "(0.000000 + 1.414213i)");
//!
//! // Exact parts and the principal branch, all through exact engines:
//! let z = &v + &i; // i√2 + i — the general resultant engine
//! assert_eq!(z.degree(), 4);
//! assert_eq!(z.abs().to_string_prec(6).trim_matches(|c| c == '(' || c == ')'), "2.414213");
//! let w = ComplexAlgebraic::from(-8).nth_root(3).unwrap();
//! assert_eq!((w.re().to_rational(), w.im().to_rational()),
//!            (Some(1.into()), None)); // 1 + i√3: im is exactly the irrational √3
//! ```
//!
//! [dashu]: https://github.com/cmpute/dashu
//! [`dashu-extras`]: https://github.com/cmpute/dashu-extras
//! [`dashu-poly`]: https://docs.rs/dashu-poly
//! [`dashu-ball`]: https://docs.rs/dashu-ball

#![deny(missing_docs)]
#![deny(clippy::dbg_macro)]
#![deny(clippy::let_underscore_must_use)]

mod arithmetic;
mod cmp;
mod complex;
mod construct;
mod convert;
mod fmt;
mod number;
mod ops;
mod pow;
#[cfg(feature = "quadratic")]
mod quadratic;
mod refine;

pub use complex::ComplexAlgebraic;
pub use fmt::DISPLAY_PRECISION;
pub use number::RealAlgebraic;
