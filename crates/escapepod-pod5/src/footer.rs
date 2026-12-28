//! POD5 file footer parsing using FlatBuffers.
//!
//! The footer contains metadata about the embedded Arrow IPC files
//! and is located at the end of the POD5 file.

use crate::error::{Error, Result};
use crate::types::{FOOTER_MAGIC, POD5_SIGNATURE, SECTION_MARKER_LENGTH};
use byteorder::{LittleEndian, ReadBytesExt};
use std::io::Cursor;

// FlatBuffer generated code would normally go here.
// For now, we'll parse the footer manually since the schema is simple.

/// Content type of an embedded file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentType {
    ReadsTable,
    SignalTable,
    RunInfoTable,
    ReadIdIndex,
    OtherIndex,
}

impl ContentType {
    fn from_i16(value: i16) -> Result<Self> {
        match value {
            0 => Ok(ContentType::ReadsTable),
            1 => Ok(ContentType::SignalTable),
            2 => Ok(ContentType::ReadIdIndex),
            3 => Ok(ContentType::OtherIndex),
            4 => Ok(ContentType::RunInfoTable),
            _ => Err(Error::InvalidFooter(format!(
                "Unknown content type: {}",
                value
            ))),
        }
    }
}

/// Format of an embedded file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    FeatherV2,
}

impl Format {
    fn from_i16(value: i16) -> Result<Self> {
        match value {
            0 => Ok(Format::FeatherV2),
            _ => Err(Error::InvalidFooter(format!("Unknown format: {}", value))),
        }
    }
}

/// Description of an embedded file within the POD5 container.
#[derive(Debug, Clone)]
pub struct EmbeddedFile {
    /// Offset from start of file to the embedded file.
    pub offset: i64,
    /// Length of the embedded file (excluding padding).
    pub length: i64,
    /// Format of the embedded file.
    #[allow(dead_code)]
    pub format: Format,
    /// Type of content in the embedded file.
    pub content_type: ContentType,
}

/// Parsed POD5 footer.
#[derive(Debug, Clone)]
pub struct Footer {
    /// Unique file identifier (UUID as string).
    pub file_identifier: String,
    /// Software that wrote this file.
    pub software: String,
    /// POD5 specification version.
    pub pod5_version: String,
    /// Embedded files (Arrow IPC tables).
    pub contents: Vec<EmbeddedFile>,
}

impl Footer {
    /// Find the embedded file with the given content type.
    pub fn find_content(&self, content_type: ContentType) -> Option<&EmbeddedFile> {
        self.contents
            .iter()
            .find(|f| f.content_type == content_type)
    }

    /// Get the reads table location.
    pub fn reads_table(&self) -> Option<&EmbeddedFile> {
        self.find_content(ContentType::ReadsTable)
    }

    /// Get the signal table location.
    pub fn signal_table(&self) -> Option<&EmbeddedFile> {
        self.find_content(ContentType::SignalTable)
    }

    /// Get the run info table location.
    pub fn run_info_table(&self) -> Option<&EmbeddedFile> {
        self.find_content(ContentType::RunInfoTable)
    }
}

/// Parse the footer from a POD5 file.
///
/// The footer is located at the end of the file with the following structure:
/// - "FOOTER\0\0" magic (8 bytes)
/// - FlatBuffer data
/// - Footer length (8 bytes, little-endian i64)
/// - Section marker (16 bytes)
/// - Signature (8 bytes)
pub fn parse_footer(data: &[u8]) -> Result<Footer> {
    let file_len = data.len();

    // Minimum size check: signature(8) + section_marker(16) + footer_len(8) + magic(8) + some footer
    if file_len < 8 + SECTION_MARKER_LENGTH + 8 + 8 + 4 {
        return Err(Error::InvalidFooter("File too small".to_string()));
    }

    // Verify end signature
    let end_sig = &data[file_len - 8..];
    if end_sig != POD5_SIGNATURE {
        return Err(Error::SignatureMismatch);
    }

    // Read footer length (before section marker and signature)
    let footer_len_offset = file_len - 8 - SECTION_MARKER_LENGTH - 8;
    let mut cursor = Cursor::new(&data[footer_len_offset..footer_len_offset + 8]);
    let footer_len = cursor.read_i64::<LittleEndian>()?;

    // Calculate footer start (after FOOTER magic). The length comes from the
    // file, so it may be negative or longer than what precedes it.
    let bad_length = || Error::InvalidFooter(format!("Invalid footer length {footer_len}"));
    let footer_len = usize::try_from(footer_len).map_err(|_| bad_length())?;
    let footer_data_start = footer_len_offset
        .checked_sub(footer_len)
        .ok_or_else(bad_length)?;
    let magic_start = footer_data_start.checked_sub(8).ok_or_else(bad_length)?;

    // Verify FOOTER magic
    if data[magic_start..magic_start + 8] != FOOTER_MAGIC {
        return Err(Error::InvalidFooter("Missing FOOTER magic".to_string()));
    }

    // Parse FlatBuffer footer
    let footer_bytes = &data[footer_data_start..footer_data_start + footer_len];
    let footer = parse_flatbuffer_footer(footer_bytes)?;

    // Readers slice the file with these, so hold them to it once, here.
    for file in &footer.contents {
        let end = file.offset.checked_add(file.length);
        if file.offset < 0 || file.length < 0 || end.is_none_or(|end| end as u64 > file_len as u64)
        {
            return Err(Error::InvalidFooter(format!(
                "{:?} (offset {}, length {}) lies outside the {file_len}-byte file",
                file.content_type, file.offset, file.length
            )));
        }
    }
    Ok(footer)
}

/// The `N` bytes at `at`, or an error if the footer ends first.
fn bytes_at<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N]> {
    data.get(at..)
        .and_then(|rest| rest.first_chunk::<N>())
        .copied()
        .ok_or_else(|| Error::InvalidFooter(format!("Footer read out of bounds at {at}")))
}

/// Parse the FlatBuffer-encoded footer data.
fn parse_flatbuffer_footer(data: &[u8]) -> Result<Footer> {
    // FlatBuffer root table offset is at the start
    if data.len() < 4 {
        return Err(Error::InvalidFooter("Footer too small".to_string()));
    }

    let root_offset = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let table_start = root_offset;

    if table_start >= data.len() {
        return Err(Error::InvalidFooter("Invalid root offset".to_string()));
    }

    // Read vtable offset - in FlatBuffers this is a signed offset that is SUBTRACTED
    // from the table position to find the vtable
    if table_start + 4 > data.len() {
        return Err(Error::InvalidFooter("Table out of bounds".to_string()));
    }
    let vtable_offset_bytes = &data[table_start..table_start + 4];
    let vtable_soffset = i32::from_le_bytes([
        vtable_offset_bytes[0],
        vtable_offset_bytes[1],
        vtable_offset_bytes[2],
        vtable_offset_bytes[3],
    ]);

    // vtable is at table_start - soffset (soffset is stored as signed but represents distance back)
    let vtable_start = if vtable_soffset >= 0 {
        table_start.checked_sub(vtable_soffset as usize)
    } else {
        // Negative soffset means vtable is AFTER the table (unusual but valid)
        table_start.checked_add(vtable_soffset.unsigned_abs() as usize)
    };

    let vtable_start =
        vtable_start.ok_or_else(|| Error::InvalidFooter("Invalid vtable offset".to_string()))?;

    if vtable_start + 4 > data.len() {
        return Err(Error::InvalidFooter("Invalid vtable".to_string()));
    }

    // Read vtable size and table size
    let vtable_size = u16::from_le_bytes([data[vtable_start], data[vtable_start + 1]]) as usize;
    let _table_size = u16::from_le_bytes([data[vtable_start + 2], data[vtable_start + 3]]);

    // Helper to read field offset from vtable
    let read_field_offset = |field_idx: usize| -> Result<Option<usize>> {
        read_vtable_field_offset(data, vtable_start, vtable_size, table_start, field_idx)
    };

    // Helper to read string at offset
    let read_string = |offset: usize| -> Result<String> {
        if offset + 4 > data.len() {
            return Err(Error::InvalidFooter(
                "String offset out of bounds".to_string(),
            ));
        }
        let str_offset = offset
            + u32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]) as usize;
        if str_offset + 4 > data.len() {
            return Err(Error::InvalidFooter(
                "String data out of bounds".to_string(),
            ));
        }
        let str_len = u32::from_le_bytes([
            data[str_offset],
            data[str_offset + 1],
            data[str_offset + 2],
            data[str_offset + 3],
        ]) as usize;
        if str_offset + 4 + str_len > data.len() {
            return Err(Error::InvalidFooter(
                "String content out of bounds".to_string(),
            ));
        }
        String::from_utf8(data[str_offset + 4..str_offset + 4 + str_len].to_vec())
            .map_err(|e| Error::InvalidFooter(format!("Invalid UTF-8 in string: {}", e)))
    };

    // Read fields: file_identifier (0), software (1), pod5_version (2), contents (3)
    let file_identifier = read_field_offset(0)?
        .map(read_string)
        .transpose()?
        .unwrap_or_default();

    let software = read_field_offset(1)?
        .map(read_string)
        .transpose()?
        .unwrap_or_default();

    let pod5_version = read_field_offset(2)?
        .map(read_string)
        .transpose()?
        .unwrap_or_else(|| "1.0.0".to_string());

    // Read contents vector
    let contents = if let Some(contents_offset) = read_field_offset(3)? {
        parse_embedded_files_vector(data, contents_offset)?
    } else {
        Vec::new()
    };

    Ok(Footer {
        file_identifier,
        software,
        pod5_version,
        contents,
    })
}

/// Parse the vector of EmbeddedFile entries.
fn parse_embedded_files_vector(data: &[u8], offset: usize) -> Result<Vec<EmbeddedFile>> {
    if offset + 4 > data.len() {
        return Err(Error::InvalidFooter(
            "Vector offset out of bounds".to_string(),
        ));
    }

    let vec_offset = offset
        + u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
    if vec_offset + 4 > data.len() {
        return Err(Error::InvalidFooter(
            "Vector data out of bounds".to_string(),
        ));
    }

    let vec_len = u32::from_le_bytes([
        data[vec_offset],
        data[vec_offset + 1],
        data[vec_offset + 2],
        data[vec_offset + 3],
    ]) as usize;

    // Each entry takes four bytes, so a count the data cannot hold is corrupt
    // and must not size an allocation.
    if vec_len > (data.len() - vec_offset - 4) / 4 {
        return Err(Error::InvalidFooter(format!(
            "Vector length {vec_len} exceeds the footer"
        )));
    }

    let mut files = Vec::with_capacity(vec_len);
    for i in 0..vec_len {
        let entry_offset_pos = vec_offset + 4 + i * 4;
        if entry_offset_pos + 4 > data.len() {
            return Err(Error::InvalidFooter(
                "Entry offset out of bounds".to_string(),
            ));
        }
        let entry_offset = entry_offset_pos
            + u32::from_le_bytes([
                data[entry_offset_pos],
                data[entry_offset_pos + 1],
                data[entry_offset_pos + 2],
                data[entry_offset_pos + 3],
            ]) as usize;

        files.push(parse_embedded_file(data, entry_offset)?);
    }

    Ok(files)
}

/// Read a field offset from a FlatBuffer vtable.
///
/// Returns the absolute offset in `data` where the field value is located,
/// or None if the field is not present.
fn read_vtable_field_offset(
    data: &[u8],
    vtable_start: usize,
    vtable_size: usize,
    table_start: usize,
    field_idx: usize,
) -> Result<Option<usize>> {
    let vtable_entry_offset = vtable_start + 4 + field_idx * 2;
    if vtable_entry_offset + 2 > vtable_start + vtable_size {
        return Ok(None);
    }
    // An entry past the end of the footer is corruption, not an absent field.
    let offset = u16::from_le_bytes(bytes_at(data, vtable_entry_offset)?) as usize;
    Ok((offset != 0).then(|| table_start + offset))
}

/// Parse a single EmbeddedFile entry.
fn parse_embedded_file(data: &[u8], table_start: usize) -> Result<EmbeddedFile> {
    if table_start + 4 > data.len() {
        return Err(Error::InvalidFooter(
            "EmbeddedFile table out of bounds".to_string(),
        ));
    }

    // Read vtable offset - subtract from table position
    let vtable_soffset = i32::from_le_bytes([
        data[table_start],
        data[table_start + 1],
        data[table_start + 2],
        data[table_start + 3],
    ]);

    let vtable_start = if vtable_soffset >= 0 {
        table_start.checked_sub(vtable_soffset as usize)
    } else {
        table_start.checked_add(vtable_soffset.unsigned_abs() as usize)
    };

    let vtable_start = vtable_start
        .ok_or_else(|| Error::InvalidFooter("Invalid EmbeddedFile vtable offset".to_string()))?;

    if vtable_start + 4 > data.len() {
        return Err(Error::InvalidFooter(
            "EmbeddedFile vtable out of bounds".to_string(),
        ));
    }

    let vtable_size = u16::from_le_bytes([data[vtable_start], data[vtable_start + 1]]) as usize;

    // Helper to read field offset
    let read_field_offset = |field_idx: usize| -> Result<Option<usize>> {
        read_vtable_field_offset(data, vtable_start, vtable_size, table_start, field_idx)
    };

    // Read fields: offset (0), length (1), format (2), content_type (3)
    let read_i64 = |field_idx: usize| -> Result<i64> {
        match read_field_offset(field_idx)? {
            Some(at) => Ok(i64::from_le_bytes(bytes_at(data, at)?)),
            None => Ok(0),
        }
    };
    let read_i16 = |field_idx: usize| -> Result<i16> {
        match read_field_offset(field_idx)? {
            Some(at) => Ok(i16::from_le_bytes(bytes_at(data, at)?)),
            None => Ok(0),
        }
    };

    let offset = read_i64(0)?;
    let length = read_i64(1)?;
    let format_val = read_i16(2)?;
    let content_type_val = read_i16(3)?;

    Ok(EmbeddedFile {
        offset,
        length,
        format: Format::from_i16(format_val)?,
        content_type: ContentType::from_i16(content_type_val)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_content_type_from_i16() {
        assert_eq!(ContentType::from_i16(0).unwrap(), ContentType::ReadsTable);
        assert_eq!(ContentType::from_i16(1).unwrap(), ContentType::SignalTable);
        assert!(ContentType::from_i16(99).is_err());
    }

    #[test]
    fn test_format_from_i16() {
        assert_eq!(Format::from_i16(0).unwrap(), Format::FeatherV2);
        assert!(Format::from_i16(99).is_err());
    }
}
