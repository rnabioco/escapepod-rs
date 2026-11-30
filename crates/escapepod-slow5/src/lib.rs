//! SLOW5/BLOW5 support for escapepod.
//!
//! This crate currently holds the byte-level codecs: per-record compression
//! (none, zlib, zstd) and signal compression (none, svb-zd, ex-zd). The BLOW5
//! container, header model and conversions are layered on top in later changes.
//! Wire formats are pinned to slow5lib 1.5.0 (file format 0.2.0).

pub mod codec;
pub mod error;

pub use error::{Error, Result, Version};
