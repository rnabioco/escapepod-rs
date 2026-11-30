//! SLOW5/BLOW5 support for escapepod.
//!
//! The byte-level codecs (`codec`): per-record compression (none, zlib, zstd)
//! and signal compression (none, svb-zd, ex-zd). On top of them, the header
//! model (`header`), the record model and its binary body (`record`), the BLOW5
//! reader/writer (`blow5`), the ASCII reader/writer (`ascii`) and the `.idx` index (`idx`). Conversions are
//! layered on in later changes. Wire formats are pinned to slow5lib 1.5.0
//! (file format 0.2.0).

pub mod ascii;
pub mod blow5;
pub mod codec;
pub mod convert;
pub mod error;
pub mod header;
pub mod idx;
pub mod mapping;
pub mod record;

pub use error::{Error, Result};
pub use header::Version;
