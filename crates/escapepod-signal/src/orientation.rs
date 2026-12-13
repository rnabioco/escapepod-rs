// SPDX-License-Identifier: MIT

//! Orient a reverse-strand alignment into read order.
//!
//! A BAM record's `SEQ`, `CIGAR` and `MD` are reference-forward, but the
//! move table (`mv`), `ts`, `ns` and the raw signal are in the order the read
//! was sequenced. A minus-strand record processed as if it were forward
//! therefore registers every base against the wrong signal (Pearson r ~ 0.006
//! on a DNA fixture), and still produces a correctly shaped tensor.
//!
//! The rule is Remora's, and what leech uses: for a reverse record,
//!
//! - the read sequence is the reverse complement of `SEQ`;
//! - the CIGAR is reversed in op order (lengths unchanged), so it walks the
//!   query and the reference from the first base sequenced;
//! - the reference slice is the reverse complement of the aligned slice
//!   (resolved and compared reference-forward *first*, then turned);
//! - per-base arrays such as qualities reverse with `SEQ`;
//! - `mv`, `ts`, `ns` and the signal never turn.
//!
//! After orienting, positions are indices into the oriented reference slice;
//! the forward-strand coordinate of oriented index `i` is
//! `reference_end - 1 - i` (see [`reference_position`]).

use crate::mapping::CigarOp;

/// A read, its CIGAR and its aligned reference slice in read order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Oriented {
    pub seq: Vec<u8>,
    pub cigar: Vec<CigarOp>,
    pub reference: Vec<u8>,
}

/// Complement of one base. Case is kept (the `MD` reconstruction lowercases
/// mismatches). IUPAC codes complement; anything else passes through, so the
/// operation stays its own inverse.
#[must_use]
pub fn complement(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'a' => b't',
        b't' => b'a',
        b'c' => b'g',
        b'g' => b'c',
        b'R' => b'Y',
        b'Y' => b'R',
        b'K' => b'M',
        b'M' => b'K',
        b'B' => b'V',
        b'V' => b'B',
        b'D' => b'H',
        b'H' => b'D',
        b'r' => b'y',
        b'y' => b'r',
        b'k' => b'm',
        b'm' => b'k',
        b'b' => b'v',
        b'v' => b'b',
        b'd' => b'h',
        b'h' => b'd',
        other => other,
    }
}

/// Reverse complement.
#[must_use]
pub fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| complement(b)).collect()
}

/// Orient `(seq, cigar, reference)` into read order.
///
/// A forward record (`is_reverse == false`) is returned unchanged. The
/// operation is its own inverse: orienting twice returns the input.
#[must_use]
pub fn orient_alignment(
    seq: &[u8],
    cigar: &[CigarOp],
    reference: &[u8],
    is_reverse: bool,
) -> Oriented {
    if !is_reverse {
        return Oriented {
            seq: seq.to_vec(),
            cigar: cigar.to_vec(),
            reference: reference.to_vec(),
        };
    }
    Oriented {
        seq: reverse_complement(seq),
        cigar: cigar.iter().rev().copied().collect(),
        reference: reverse_complement(reference),
    }
}

/// The forward-strand coordinate of index `i` of an oriented reference slice
/// whose alignment ends (exclusive) at `reference_end`, or `i + reference_start`
/// for a forward record. `None` if `i` falls outside the slice.
#[must_use]
pub fn reference_position(
    i: usize,
    reference_start: usize,
    reference_end: usize,
    is_reverse: bool,
) -> Option<usize> {
    if reference_start + i >= reference_end {
        return None;
    }
    Some(if is_reverse {
        reference_end - 1 - i
    } else {
        reference_start + i
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::CigarKind;

    fn cig() -> Vec<CigarOp> {
        vec![
            CigarOp::new(CigarKind::SoftClip, 2),
            CigarOp::new(CigarKind::Match, 5),
            CigarOp::new(CigarKind::Deletion, 1),
            CigarOp::new(CigarKind::Match, 3),
            CigarOp::new(CigarKind::SoftClip, 4),
        ]
    }

    #[test]
    fn a_forward_record_is_returned_unchanged() {
        let o = orient_alignment(b"ACGTACGTAC", &cig(), b"ACGTAcGTACG", false);
        assert_eq!(o.seq, b"ACGTACGTAC");
        assert_eq!(o.cigar, cig());
        assert_eq!(o.reference, b"ACGTAcGTACG");
    }

    #[test]
    fn a_reverse_record_is_turned_end_for_end() {
        let o = orient_alignment(b"AACGT", &cig(), b"GGAtC", true);
        assert_eq!(o.seq, b"ACGTT");
        assert_eq!(o.reference, b"GaTCC");
        let kinds: Vec<_> = o.cigar.iter().map(|c| (c.kind, c.len)).collect();
        assert_eq!(kinds.first(), Some(&(CigarKind::SoftClip, 4)));
        assert_eq!(kinds.last(), Some(&(CigarKind::SoftClip, 2)));
    }

    #[test]
    fn orienting_twice_returns_the_input() {
        let seq = b"ACGTNRYacgt".to_vec();
        let reference = b"TTGCAnKMcc".to_vec();
        let once = orient_alignment(&seq, &cig(), &reference, true);
        let twice = orient_alignment(&once.seq, &once.cigar, &once.reference, true);
        assert_eq!(twice.seq, seq);
        assert_eq!(twice.cigar, cig());
        assert_eq!(twice.reference, reference);
    }

    #[test]
    fn oriented_indices_map_back_to_forward_coordinates() {
        // Forward: slice [10, 15) — index 0 is 10.
        assert_eq!(reference_position(0, 10, 15, false), Some(10));
        // Reverse: index 0 is the last forward base, 14.
        assert_eq!(reference_position(0, 10, 15, true), Some(14));
        assert_eq!(reference_position(4, 10, 15, true), Some(10));
        assert_eq!(reference_position(5, 10, 15, true), None);
    }
}
