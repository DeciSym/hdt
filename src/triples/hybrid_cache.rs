//! Cache file format for HybridTripleAccess
//!
//! This module provides functionality to serialize/deserialize the in-memory
//! structures used by HybridTripleAccess, allowing them to be prebuilt from
//! TriplesBitmap and reused.
//!
//! Cache file format (.hdt.index.v5-rust-cache):
//! ```text
//! [ControlInfo]                     (HDT ControlInfo structure with type=Index)
//!   - format: "<http://purl.org/HDT/hdt#cacheV5>"
//!   - properties["order"]           (SPO=1, SOP=2, PSO=3, etc.)
//!   - properties["numTriples"]      (total number of triples)
//!   - properties["headerSize"]      (size of HDT header section in bytes)
//!   - properties["hdtFingerprint"]  (fingerprint of the HDT file, see Validation; absent from caches
//!                                    written before it was added)
//! [Wavelet Y]                       (variable - bincode serialized QWaveletTree)
//! [Bitmap Y Offset: u64]            (8 bytes - offset in HDT file where bitmap_y begins)
//! [Bitmap Z Offset: u64]            (8 bytes - offset in HDT file where bitmap_z begins)
//! [Sequence Z Offset: u64]          (8 bytes - offset in HDT file where sequence_z begins)
//! [Dictionary Offset: u64]          (8 bytes - offset in HDT file where Dictionary section begins)
//! [Dict Shared Offset: u64]         (8 bytes - offset where shared dictionary section begins)
//! [Dict Subjects Offset: u64]       (8 bytes - offset where subjects dictionary section begins)
//! [Dict Predicates Offset: u64]     (8 bytes - offset where predicates dictionary section begins)
//! [Dict Objects Offset: u64]        (8 bytes - offset where objects dictionary section begins)
//! [Triples Offset: u64]             (8 bytes - offset in HDT file where Triples section begins)
//! [Op Index Bitmap]                 (variable - serialized Bitmap, offset returned by read_from_file())
//! [Op Index Sequence]               (variable - serialized Sequence)
//! ```
//!
//! ## Design Rationale
//! - **Stored in cache (in memory)**: wavelet_y - computed structure, expensive to rebuild, always loaded
//! - **Stored in cache (on disk)**: op_index.bitmap, op_index.sequence - can be accessed on-demand or mmapped
//! - **File offsets only**: bitmap_y, bitmap_z - read directly from HDT file on-demand
//! - **File offsets only**: sequence_z - metadata parsed during MmapSequence::from_mmap()
//! - **Version 5 changes**: Use ControlInfo structure, moved order/numTriples/headerSize to properties
//!
//! ## Validation
//! A cache is only valid for the HDT file it was built from, and nothing stops that file from being
//! replaced while the cache stays behind. So every load scans the layout of the HDT file
//! (`HdtLayout::scan`, a few small reads) and checks the cache against it: the section offsets,
//! `order`, `numTriples`, `headerSize` and the fingerprint must all match. The fingerprint, a CRC-64
//! over each section's preamble and stored CRC32, catches a file whose sections have the same sizes
//! but different contents. A cache that doesn't match is rebuilt. A cache written before the
//! fingerprint was added is rebuilt too where its directory is writable; elsewhere, such as on a
//! read-only mount, it is used as long as its offsets match.

use crate::containers::AdjList;
use crate::containers::Bitmap;
use crate::containers::ControlInfo;
use crate::containers::Sequence;
use crate::containers::bitmap_access::build_rank_index;
use crate::containers::vbyte::read_vbyte;
use crate::triples::Order;
use crate::triples::TriplesBitmap;
use crate::triples::WT;
use bytesize::ByteSize;
use crc::Digest;
use fs2::FileExt;
use log::debug;
use log::info;
use log::warn;
use memmap2::Mmap;
use qwt::mem_dbg::{MemSize, SizeFlags};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const CACHE_EXT: &str = "index.v5-rust-cache";
const CACHE_FORMAT: &str = "<http://purl.org/HDT/hdt#cacheV5>";
/// Cache property holding the fingerprint of the HDT file the cache was built from.
const FINGERPRINT_KEY: &str = "hdtFingerprint";
/// The CRC behind [`HdtLayout::fingerprint`].
static FINGERPRINT_CRC: crc::Crc<u64> = crc::Crc::<u64>::new(&crc::CRC_64_XZ);
/// The CRC that ends every section preamble.
static PREAMBLE_CRC: crc::Crc<u8> = crc::Crc::<u8>::new(&crc::CRC_8_SMBUS);

/// Typed error for everything that can go wrong when loading, validating,
/// or generating a `HybridCache`. Replaces the previous `Box<dyn Error>`
/// surface so callers (notably `Hdt::new_hybrid_cache`) get structured
/// errors with intact source chains.
#[derive(thiserror::Error, Debug)]
pub enum HybridCacheError {
    #[error("IO error")]
    Io(#[from] std::io::Error),
    #[error("failed to read HDT control info")]
    ControlInfo(#[from] crate::containers::control_info::Error),
    #[error("failed to read HDT header")]
    Header(#[from] crate::header::Error),
    #[error("failed to read HDT bitmap")]
    Bitmap(#[from] crate::containers::bitmap::Error),
    #[error("failed to read HDT sequence")]
    Sequence(#[from] crate::containers::sequence::Error),
    #[error("failed to read HDT dictionary section")]
    DictSect(#[from] crate::dict_sect_pfc::Error),
    #[error("failed to construct HDT triples section")]
    Triples(#[from] crate::triples::Error),
    #[error("bincode decode error")]
    BincodeDecode(#[from] bincode::error::DecodeError),
    #[error("bincode encode error")]
    BincodeEncode(#[from] bincode::error::EncodeError),
    #[error("invalid cache control type: expected Index, found {found:?}")]
    InvalidControlType { found: crate::containers::ControlType },
    #[error("unsupported cache format: expected {expected}, found {found}")]
    UnsupportedFormat { expected: String, found: String },
    #[error("missing required cache property: {0}")]
    MissingProperty(&'static str),
    #[error("invalid value for cache property {key}: {value}")]
    InvalidProperty { key: &'static str, value: String },
    #[error("HDT file has no triples; hybrid cache cannot be created")]
    EmptyHdt,
    #[error("DictSectPFC read worker thread panicked")]
    DictSectThreadPanic,
    #[error("failed to canonicalize HDT path {path}")]
    Canonicalize {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to {op} cache lock file {path}")]
    Lock {
        op: &'static str,
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to atomically rename cache temp {tmp} to {final_path}")]
    Rename {
        tmp: String,
        final_path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("cache does not match its HDT file: {0}")]
    Stale(String),
    #[error("cannot write a cache file in {dir}")]
    Unwritable {
        dir: String,
        #[source]
        source: std::io::Error,
    },
}

pub type HybridCacheResult<T> = core::result::Result<T, HybridCacheError>;

/// Canonicalize the HDT path so that two callers that reach the same file
/// via different relative paths still hash to the same lock file.
fn canonical_hdt_path(path: &Path) -> HybridCacheResult<PathBuf> {
    path.canonicalize()
        .map_err(|source| HybridCacheError::Canonicalize { path: path.display().to_string(), source })
}

/// Build the path of the lock file used to serialize cache generation for
/// the given canonical HDT path. Lives in the system temp directory under
/// `hdt-hybrid-cache-locks/`, keyed by the FNV-style hash of the path.
fn cache_lock_file_path(canonical_hdt_path: &Path) -> HybridCacheResult<PathBuf> {
    let mut hasher = DefaultHasher::new();
    canonical_hdt_path.as_os_str().hash(&mut hasher);
    let lock_name = format!("hdt-hybrid-cache-{:016x}.lock", hasher.finish());
    let lock_root = std::env::temp_dir().join("hdt-hybrid-cache-locks");
    std::fs::create_dir_all(&lock_root).map_err(|source| HybridCacheError::Lock {
        op: "create directory for",
        path: lock_root.display().to_string(),
        source,
    })?;
    Ok(lock_root.join(lock_name))
}

fn open_cache_lock_file(canonical_hdt_path: &Path) -> HybridCacheResult<(File, PathBuf)> {
    let lock_path = cache_lock_file_path(canonical_hdt_path)?;
    let lock_file =
        OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lock_path).map_err(
            |source| HybridCacheError::Lock { op: "open", path: lock_path.display().to_string(), source },
        )?;
    Ok((lock_file, lock_path))
}

fn unlock_cache_lock(lock_file: &File, lock_path: &Path, mode: &'static str) -> HybridCacheResult<()> {
    FileExt::unlock(lock_file).map_err(|source| HybridCacheError::Lock {
        op: match mode {
            "shared" => "release shared",
            "exclusive" => "release exclusive",
            _ => "release",
        },
        path: lock_path.display().to_string(),
        source,
    })
}

/// Where the sections of an HDT file begin, and a fingerprint of their contents.
///
/// [`HdtLayout::scan`] reads only control information, section preambles and the CRC32 that ends
/// each dictionary and triples section, and seeks past everything else, so a scan takes a few small
/// reads whatever the size of the file. The fingerprint is a CRC-64 over the preambles and CRC32s it
/// reads: it changes when the contents of any section change, even if every size stays the same.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct HdtLayout {
    header_size: u64,
    order: Order,
    num_triples: usize,
    dictionary_offset: u64,
    dict_shared_offset: u64,
    dict_subjects_offset: u64,
    dict_predicates_offset: u64,
    dict_objects_offset: u64,
    triples_offset: u64,
    bitmap_y_offset: u64,
    bitmap_z_offset: u64,
    sequence_z_offset: u64,
    fingerprint: u64,
}

impl HdtLayout {
    /// Scans the HDT file that `reader` reads, from its start.
    pub(crate) fn scan<R: BufRead + Seek>(reader: &mut R) -> HybridCacheResult<Self> {
        let mut fingerprint = FINGERPRINT_CRC.digest();
        reader.rewind()?;
        ControlInfo::read(reader)?;
        let header_size = skip_header(reader)?;
        let dictionary_offset = reader.stream_position()?;
        ControlInfo::read(reader)?;
        let dict_shared_offset = reader.stream_position()?;
        skip_dict_section(reader, &mut fingerprint)?;
        let dict_subjects_offset = reader.stream_position()?;
        skip_dict_section(reader, &mut fingerprint)?;
        let dict_predicates_offset = reader.stream_position()?;
        skip_dict_section(reader, &mut fingerprint)?;
        let dict_objects_offset = reader.stream_position()?;
        skip_dict_section(reader, &mut fingerprint)?;
        let triples_offset = reader.stream_position()?;
        let order = read_order(&ControlInfo::read(reader)?)?;
        let bitmap_y_offset = reader.stream_position()?;
        skip_bitmap(reader, &mut fingerprint)?;
        let bitmap_z_offset = reader.stream_position()?;
        skip_bitmap(reader, &mut fingerprint)?;
        skip_sequence(reader, &mut fingerprint)?; // sequence_y
        let sequence_z_offset = reader.stream_position()?;
        let num_triples = skip_sequence(reader, &mut fingerprint)?;
        Ok(Self {
            header_size,
            order,
            num_triples,
            dictionary_offset,
            dict_shared_offset,
            dict_subjects_offset,
            dict_predicates_offset,
            dict_objects_offset,
            triples_offset,
            bitmap_y_offset,
            bitmap_z_offset,
            sequence_z_offset,
            fingerprint: fingerprint.finalize(),
        })
    }

    /// Scans the HDT file at `path`.
    fn scan_path(path: &Path) -> HybridCacheResult<Self> {
        Self::scan(&mut BufReader::new(File::open(path)?))
    }

    /// The fingerprint as the cache stores it.
    fn fingerprint_hex(&self) -> String {
        format!("{:016x}", self.fingerprint)
    }
}

/// Parses the `order` property of the triples section's control information.
fn read_order(triples_ci: &ControlInfo) -> HybridCacheResult<Order> {
    let order_value = triples_ci.get("order").ok_or(HybridCacheError::MissingProperty("order"))?;
    let order_num = order_value
        .parse::<u32>()
        .map_err(|_| HybridCacheError::InvalidProperty { key: "order", value: order_value.clone() })?;
    Order::try_from(order_num).map_err(|_| HybridCacheError::InvalidProperty { key: "order", value: order_value })
}

/// Advance the reader past the header section without parsing its N-Triples,
/// returning the length of its data. Mirrors [`crate::header::Header::read`].
fn skip_header<R: BufRead + Seek>(reader: &mut R) -> HybridCacheResult<u64> {
    use crate::header::Error;
    let header_ci = ControlInfo::read(reader)?;
    let value = header_ci.get("length").ok_or(Error::MissingHeaderLength)?;
    let length = value.parse::<u64>().map_err(|_| Error::InvalidHeaderLength(value))?;
    seek_forward(reader, length)?;
    Ok(length)
}

/// Advance the reader past a DictSectPFC section without allocating its
/// packed data or computing its CRC32. Only the header bytes (preamble +
/// 3 vbytes + CRC8), the embedded Sequence header and the CRC32s are read;
/// the bulk data (packed strings) is seeked past. Mirrors
/// [`crate::DictSectPFC::read`], and adds what it reads to `fingerprint`.
///
/// The cache writer needs the stream position of each section but never
/// inspects the dictionary data itself. Skipping avoids allocating ~1.5 GB
/// for the largest section and saves the CRC32 computation over that data.
fn skip_dict_section<R: BufRead + Seek>(reader: &mut R, fingerprint: &mut Digest<u64>) -> HybridCacheResult<()> {
    use crate::dict_sect_pfc::Error;

    // [preamble: u8] [num_strings: vbyte] [packed_length: vbyte] [block_size: vbyte] [CRC8: u8]
    let mut preamble = vec![read_u8(reader)?];
    if preamble[0] != 2 {
        return Err(Error::DictSectNotPfc(preamble[0]).into());
    }
    let (_num_strings, bytes) = read_vbyte(reader)?;
    preamble.extend_from_slice(&bytes);
    let (packed_length, bytes) = read_vbyte(reader)?;
    preamble.extend_from_slice(&bytes);
    let (_block_size, bytes) = read_vbyte(reader)?;
    preamble.extend_from_slice(&bytes);
    let (computed, stored) = read_preamble_crc8(reader, &preamble)?;
    if computed != stored {
        return Err(Error::InvalidCrc8Checksum(computed, stored).into());
    }
    fingerprint.update(&preamble);

    // [Sequence section: header + data + CRC32]
    skip_sequence(reader, fingerprint)?;

    // [packed_data: packed_length bytes] [CRC32: 4 bytes]
    skip_data(reader, packed_length as u64, fingerprint)?;
    Ok(())
}

/// Advance the reader past a Sequence section without reading its data,
/// returning its number of entries. Mirrors [`Sequence::read`], and adds the
/// header and CRC32 it reads to `fingerprint`.
fn skip_sequence<R: BufRead + Seek>(reader: &mut R, fingerprint: &mut Digest<u64>) -> HybridCacheResult<usize> {
    use crate::containers::sequence::Error;

    // [type: u8] [bits_per_entry: u8] [entries: vbyte] [CRC8: u8]
    let mut preamble = vec![read_u8(reader)?];
    if preamble[0] != 1 {
        return Err(Error::UnsupportedSequenceType(preamble[0]).into());
    }
    let bits_per_entry = read_u8(reader)?;
    preamble.push(bits_per_entry);
    if bits_per_entry > 64 {
        return Err(Error::EntrySizeTooLarge(bits_per_entry.into()).into());
    }
    let (entries, bytes) = read_vbyte(reader)?;
    preamble.extend_from_slice(&bytes);
    let (computed, stored) = read_preamble_crc8(reader, &preamble)?;
    if computed != stored {
        return Err(Error::InvalidCrc8Checksum(computed, stored).into());
    }
    fingerprint.update(&preamble);

    // Data is byte-aligned: ceil(entries * bits_per_entry / 8) bytes,
    // followed by a 4-byte CRC32 trailer.
    let data_bits = (entries as u64)
        .checked_mul(bits_per_entry.into())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "sequence length overflows u64"))?;
    skip_data(reader, data_bits.div_ceil(8), fingerprint)?;
    Ok(entries)
}

/// Advance the reader past a Bitmap section without reading its data.
/// Mirrors [`Bitmap::read`], and adds the header and CRC32 it reads to
/// `fingerprint`.
fn skip_bitmap<R: BufRead + Seek>(reader: &mut R, fingerprint: &mut Digest<u64>) -> HybridCacheResult<()> {
    use crate::containers::bitmap::Error;

    // [type: u8] [num_bits: vbyte] [CRC8: u8]
    let mut preamble = vec![read_u8(reader)?];
    if preamble[0] != 1 {
        return Err(Error::UnsupportedBitmapType(preamble[0]).into());
    }
    let (num_bits, bytes) = read_vbyte(reader)?;
    preamble.extend_from_slice(&bytes);
    let (computed, stored) = read_preamble_crc8(reader, &preamble)?;
    if computed != stored {
        return Err(Error::InvalidCrc8Checksum(computed, stored).into());
    }
    fingerprint.update(&preamble);

    // Data is byte-aligned: ceil(num_bits / 8) bytes, followed by a 4-byte
    // CRC32 trailer.
    skip_data(reader, (num_bits as u64).div_ceil(8), fingerprint)?;
    Ok(())
}

fn read_u8<R: Read>(reader: &mut R) -> std::io::Result<u8> {
    let mut byte = [0u8];
    reader.read_exact(&mut byte)?;
    Ok(byte[0])
}

/// Reads the CRC8 that ends a section preamble, returning it after the one
/// computed over `preamble`.
fn read_preamble_crc8<R: Read>(reader: &mut R, preamble: &[u8]) -> std::io::Result<(u8, u8)> {
    Ok((PREAMBLE_CRC.checksum(preamble), read_u8(reader)?))
}

/// Seeks past `len` bytes of section data, then reads the CRC32 that ends
/// the section into `fingerprint`.
fn skip_data<R: BufRead + Seek>(reader: &mut R, len: u64, fingerprint: &mut Digest<u64>) -> std::io::Result<()> {
    seek_forward(reader, len)?;
    let mut crc32 = [0u8; 4];
    reader.read_exact(&mut crc32)?;
    fingerprint.update(&crc32);
    Ok(())
}

fn seek_forward<R: Seek>(reader: &mut R, len: u64) -> std::io::Result<()> {
    let len = i64::try_from(len).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "section length does not fit in an i64")
    })?;
    reader.seek_relative(len)
}

/// Fails unless `control_info` heads a cache in the format this version writes.
fn check_kind(control_info: &ControlInfo) -> HybridCacheResult<()> {
    use crate::containers::ControlType;

    // Verify it's an Index type
    if control_info.control_type != ControlType::Index {
        return Err(HybridCacheError::InvalidControlType { found: control_info.control_type });
    }

    // Verify format
    if control_info.format != CACHE_FORMAT {
        return Err(HybridCacheError::UnsupportedFormat {
            expected: CACHE_FORMAT.to_owned(),
            found: control_info.format.clone(),
        });
    }
    Ok(())
}

/// Checks a cache's control information against the layout of the HDT file it
/// sits next to. Returns whether it holds a fingerprint: a cache written before
/// fingerprints were added can only be checked against the layout.
fn check_control_info(control_info: &ControlInfo, layout: &HdtLayout) -> HybridCacheResult<bool> {
    check_kind(control_info)?;
    let expected = [
        ("order", (layout.order.clone() as u8).to_string()),
        ("numTriples", layout.num_triples.to_string()),
        ("headerSize", layout.header_size.to_string()),
    ];
    for (key, value) in expected {
        let found = control_info.properties.get(key).ok_or(HybridCacheError::MissingProperty(key))?;
        if *found != value {
            return Err(stale(key, found, value));
        }
    }
    match control_info.properties.get(FINGERPRINT_KEY) {
        None => Ok(false),
        Some(found) if *found == layout.fingerprint_hex() => Ok(true),
        Some(found) => Err(stale(FINGERPRINT_KEY, found, layout.fingerprint_hex())),
    }
}

fn stale(what: &str, cached: impl fmt::Display, actual: impl fmt::Display) -> HybridCacheError {
    HybridCacheError::Stale(format!("{what} is {cached} in the cache but {actual} in the HDT file"))
}

/// What [`HybridCache::open_checked`] found.
enum Checked {
    /// A cache that matches its HDT file, fingerprint included, and the map it was decoded from.
    Verified(Box<HybridCache>, Arc<Mmap>),
    /// A cache written before fingerprints were added, whose control information matches the HDT
    /// file. It has not been decoded in full, so its offsets are still unchecked.
    NoFingerprint,
}

/// Maps `file`. Like every map of an HDT or cache file in this crate, this
/// relies on the file not changing while it is mapped: hdt replaces a cache
/// file by renaming a new one over it, never by writing into it.
fn map_file(file: &File) -> std::io::Result<Arc<Mmap>> {
    // SAFETY: see above.
    Ok(Arc::new(unsafe { Mmap::map(file) }?))
}

/// Cached structures for HybridTripleAccess
///
/// ## Storage Strategy:
/// - **In cache (in memory)**: wavelet_y — computed/built structures loaded into memory
/// - **In cache (on disk)**: rank indices for bitmap_y, bitmap_z, and
///   op_index.bitmap; op_index.bitmap itself; op_index.sequence. All mmaped
///   at load time and accessed via slice indexing.
/// - **HDT file offsets**: bitmap_y, bitmap_z, sequence_z, dictionary sections —
///   read from HDT file on-demand via shared mmap.
/// - **Metadata in ControlInfo**: order, numTriples, headerSize stored in properties.
pub struct HybridCache {
    /// Control information containing metadata (order, numTriples, headerSize)
    pub control_info: ControlInfo,
    /// Wavelet tree (stored in cache file, always loaded into memory)
    pub wavelet_y: WT,
    /// File offset where bitmap_y begins in HDT file
    pub bitmap_y_offset: u64,
    /// File offset where bitmap_z (adjlist_z.bitmap) begins in HDT file
    pub bitmap_z_offset: u64,
    /// File offset where sequence_z (adjlist_z.sequence) begins in HDT file
    pub sequence_z_offset: u64,
    /// File offset where Dictionary section begins in HDT file
    pub dictionary_offset: u64,
    /// File offset where shared dictionary section begins
    pub dict_shared_offset: u64,
    /// File offset where subjects dictionary section begins
    pub dict_subjects_offset: u64,
    /// File offset where predicates dictionary section begins
    pub dict_predicates_offset: u64,
    /// File offset where objects dictionary section begins
    pub dict_objects_offset: u64,
    /// File offset where Triples section begins in HDT file
    pub triples_offset: u64,
    /// Offset inside the cache file where the bitmap_y rank index begins.
    /// A dense `[u64]` array; `MmapBitmap::from_mmap_with_rank_index` wraps it.
    pub bitmap_y_rank_index_offset: u64,
    /// Offset inside the cache file where the bitmap_z (= adjlist_z.bitmap)
    /// rank index begins.
    pub bitmap_z_rank_index_offset: u64,
    /// Offset inside the cache file where the op_index.bitmap rank index begins.
    pub op_index_bitmap_rank_index_offset: u64,
    /// Offset inside the cache file where the op_index bitmap section begins.
    /// Stored explicitly because its position now depends on the combined
    /// size of the three rank indices that precede it, which can't be
    /// reconstructed from the fixed-size header alone.
    pub op_index_bitmap_offset: u64,
}

impl fmt::Debug for HybridCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "in-memory size {}: {{ {} wavelet_y }}",
            ByteSize(self.wavelet_y.mem_size(SizeFlags::default()) as u64),
            ByteSize(self.wavelet_y.mem_size(SizeFlags::default()) as u64),
        )
    }
}

impl HybridCache {
    /// Get the triple ordering from cache metadata
    pub fn order(&self) -> HybridCacheResult<Order> {
        let value = self.control_info.get("order").ok_or(HybridCacheError::MissingProperty("order"))?;
        let parsed = value
            .parse::<u8>()
            .map_err(|_| HybridCacheError::InvalidProperty { key: "order", value: value.clone() })?;
        Order::try_from(parsed as u32).map_err(|_| HybridCacheError::InvalidProperty { key: "order", value })
    }

    /// Get the number of triples from cache metadata
    pub fn num_triples(&self) -> HybridCacheResult<usize> {
        let value = self.control_info.get("numTriples").ok_or(HybridCacheError::MissingProperty("numTriples"))?;
        value.parse::<usize>().map_err(|_| HybridCacheError::InvalidProperty { key: "numTriples", value })
    }

    /// Get the header size from cache metadata
    pub fn header_size(&self) -> HybridCacheResult<u64> {
        let value = self.control_info.get("headerSize").ok_or(HybridCacheError::MissingProperty("headerSize"))?;
        value.parse::<u64>().map_err(|_| HybridCacheError::InvalidProperty { key: "headerSize", value })
    }

    /// Checks that this cache belongs to the HDT file `layout` was scanned
    /// from, as described in the module docs. A cache without a fingerprint
    /// passes if everything else matches.
    pub(crate) fn check(&self, layout: &HdtLayout) -> HybridCacheResult<()> {
        check_control_info(&self.control_info, layout)?;
        let offsets = [
            ("dictionary offset", self.dictionary_offset, layout.dictionary_offset),
            ("shared dictionary offset", self.dict_shared_offset, layout.dict_shared_offset),
            ("subjects dictionary offset", self.dict_subjects_offset, layout.dict_subjects_offset),
            ("predicates dictionary offset", self.dict_predicates_offset, layout.dict_predicates_offset),
            ("objects dictionary offset", self.dict_objects_offset, layout.dict_objects_offset),
            ("triples offset", self.triples_offset, layout.triples_offset),
            ("bitmap_y offset", self.bitmap_y_offset, layout.bitmap_y_offset),
            ("bitmap_z offset", self.bitmap_z_offset, layout.bitmap_z_offset),
            ("sequence_z offset", self.sequence_z_offset, layout.sequence_z_offset),
        ];
        for (what, cached, actual) in offsets {
            if cached != actual {
                return Err(stale(what, cached, actual));
            }
        }
        Ok(())
    }
}

impl HybridCache {
    /// Smart constructor: Load cache if exists, otherwise create it.
    ///
    /// An existing cache is only used if it belongs to the HDT file, as
    /// described in the module docs; one that doesn't is rebuilt.
    ///
    /// Uses a cross-process advisory file lock keyed on the canonical HDT
    /// path so that concurrent loaders never duplicate cache generation work
    /// and never observe a half-written cache file. The lock pattern is:
    ///
    /// 1. Acquire a shared lock and try to read an existing cache.
    /// 2. If the cache exists, parses and matches the HDT file, return it
    ///    (shared lock allows multiple concurrent readers).
    /// 3. Otherwise upgrade to an exclusive lock, re-check the cache, and
    ///    only generate if it is still missing, unreadable or stale.
    /// 4. The writer always emits to a temporary file first and atomically
    ///    renames it into place, so readers either see the previous cache
    ///    or the next one — never a partial file.
    ///
    /// # Arguments
    /// * `hdt_path` - Path to the HDT file
    ///
    /// # Cache File Location
    /// `<hdt_filename>.index.v5-rust-cache`, alongside the HDT file.
    /// The lock file lives in `${TMPDIR}/hdt-hybrid-cache-locks/`.
    ///
    /// # Returns
    /// Returns a tuple `(HybridCache, u64)` where:
    /// - `HybridCache`: The loaded/created cache
    /// - `u64`: File offset in the cache file where the OpIndex bitmap begins
    pub fn from_hdt_path(hdt_path: impl AsRef<Path>) -> HybridCacheResult<(Self, u64)> {
        let hdt_path = hdt_path.as_ref();
        let (cache, _cache_map) = Self::load_or_create(hdt_path, &HdtLayout::scan_path(hdt_path)?)?;
        let op_index_bitmap_offset = cache.op_index_bitmap_offset;
        Ok((cache, op_index_bitmap_offset))
    }

    /// [`Self::from_hdt_path`], but checks the cache against `layout`, which
    /// the caller has scanned from the HDT file, and returns a map of the
    /// cache file in place of the op-index offset (which is
    /// `op_index_bitmap_offset`). A caller that has mapped the HDT file can
    /// scan the mapping, which costs no system calls. The cache was decoded
    /// from the returned map, so the map holds the cache that was checked,
    /// even if another process has since replaced the file.
    pub(crate) fn load_or_create(hdt_path: &Path, layout: &HdtLayout) -> HybridCacheResult<(Self, Arc<Mmap>)> {
        let canonical = canonical_hdt_path(hdt_path)?;
        let (lock_file, lock_path) = open_cache_lock_file(&canonical)?;

        let cache_path = Self::get_cache_path(hdt_path);

        // Reader path: shared lock allows many concurrent loaders to share an
        // already-built cache without blocking each other.
        FileExt::lock_shared(&lock_file).map_err(|source| HybridCacheError::Lock {
            op: "acquire shared",
            path: lock_path.display().to_string(),
            source,
        })?;

        match Self::open_checked(&cache_path, layout) {
            Ok(Checked::Verified(cache, cache_map)) => {
                debug!("Loaded cache successfully");
                debug!("{cache:#?}");
                unlock_cache_lock(&lock_file, &lock_path, "shared")?;
                return Ok((*cache, cache_map));
            }
            Ok(Checked::NoFingerprint) => {
                info!("Cache {} predates cache fingerprints; trying to rebuild it", cache_path.display());
            }
            Err(HybridCacheError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                debug!("Cache not found, generating from HDT file...");
            }
            Err(e) => warn!("Cannot use cache {}: {e}; regenerating it", cache_path.display()),
        }

        unlock_cache_lock(&lock_file, &lock_path, "shared")?;

        // Writer path: serialize cache regeneration. We must release the
        // shared lock first because flock() upgrade is not portable.
        FileExt::lock_exclusive(&lock_file).map_err(|source| HybridCacheError::Lock {
            op: "acquire exclusive",
            path: lock_path.display().to_string(),
            source,
        })?;

        // Re-check after acquiring the exclusive lock — another process may
        // have generated the cache while we were waiting.
        let result = match Self::open_checked(&cache_path, layout) {
            Ok(Checked::Verified(cache, cache_map)) => Ok((*cache, cache_map)),
            Ok(Checked::NoFingerprint) => Self::rebuild_or_keep(hdt_path, &cache_path, layout),
            Err(_) => Self::write_cache_and_map(hdt_path),
        };
        unlock_cache_lock(&lock_file, &lock_path, "exclusive")?;
        result
    }

    /// Maps the cache at `cache_path` and checks it against `layout`,
    /// decoding it in full only if its control information matches.
    fn open_checked(cache_path: &Path, layout: &HdtLayout) -> HybridCacheResult<Checked> {
        let cache_map = map_file(&File::open(cache_path)?)?;
        let control_info = ControlInfo::read(&mut std::io::Cursor::new(&cache_map[..]))?;
        if !check_control_info(&control_info, layout)? {
            return Ok(Checked::NoFingerprint);
        }
        let cache = Self::read_from_bytes(&cache_map)?;
        cache.check(layout)?;
        Ok(Checked::Verified(Box::new(cache), cache_map))
    }

    /// Replaces a cache written before fingerprints were added. Where no new
    /// cache can be written, as on a read-only mount, keeps the old one if
    /// its offsets match the HDT file: its contents can't be checked, but
    /// failing instead would leave such a file with no cache at all.
    ///
    /// The old cache is mapped only once the rebuild has failed, as Windows
    /// can't replace a file that is open or mapped. The caller's exclusive
    /// lock keeps other loaders from replacing it in between.
    fn rebuild_or_keep(
        hdt_path: &Path, cache_path: &Path, layout: &HdtLayout,
    ) -> HybridCacheResult<(Self, Arc<Mmap>)> {
        let error = match Self::write_cache_and_map(hdt_path) {
            Ok(rebuilt) => return Ok(rebuilt),
            Err(error) => error,
        };
        let old_map = map_file(&File::open(cache_path)?)?;
        let cache = Self::read_from_bytes(&old_map)?;
        cache.check(layout)?;
        info!(
            "Cannot rebuild the cache for {} ({error}); using the existing one, which has no fingerprint to check",
            hdt_path.display()
        );
        Ok((cache, old_map))
    }

    /// Get the cache file path for a given HDT file
    pub fn get_cache_path(hdt_path: impl AsRef<Path>) -> std::path::PathBuf {
        let hdt_path = hdt_path.as_ref();
        let mut cache_path = hdt_path.to_path_buf();

        // Get the original filename
        let file_name = hdt_path.file_name().and_then(|n| n.to_str()).unwrap_or("unknown");

        // Append cache extension: myfile.hdt -> myfile.hdt.index.v5-rust-cache
        let cache_file_name = format!("{file_name}.{CACHE_EXT}");
        cache_path.set_file_name(cache_file_name);

        cache_path
    }

    /// Builds the cache for the HDT file at `hdt_path` and writes it next to
    /// that file, replacing any cache already there. Returns the cache and
    /// the offset in the cache file where the OpIndex bitmap begins.
    pub fn write_cache_from_hdt_file(hdt_path: &Path) -> HybridCacheResult<(Self, u64)> {
        let (cache, _cache_file) = Self::write_cache(hdt_path)?;
        let op_index_bitmap_offset = cache.op_index_bitmap_offset;
        Ok((cache, op_index_bitmap_offset))
    }

    /// [`Self::write_cache`], but returns a map of the new cache file.
    fn write_cache_and_map(hdt_path: &Path) -> HybridCacheResult<(Self, Arc<Mmap>)> {
        let (cache, cache_file) = Self::write_cache(hdt_path)?;
        Ok((cache, map_file(&cache_file)?))
    }

    /// [`Self::write_cache_from_hdt_file`], but returns the new cache file in
    /// place of the op-index offset.
    fn write_cache(hdt_path: &Path) -> HybridCacheResult<(Self, File)> {
        use crate::containers::ControlType;
        use std::collections::BTreeMap;
        use std::io::Seek;

        let mut reader = std::io::BufReader::new(std::fs::File::open(hdt_path)?);
        // Scan through the handle the cache is built from, so the fingerprint
        // describes the bytes read even if the file is replaced meanwhile.
        let layout = HdtLayout::scan(&mut reader)?;

        // QWT library panics on empty data, so skip cache for empty HDT files.
        if layout.num_triples == 0 {
            return Err(HybridCacheError::EmptyHdt);
        }

        // Building the cache is the expensive part, so check first that it
        // can be written next to the HDT file: a read-only mount, for one,
        // can't take it.
        let cache_path = Self::get_cache_path(hdt_path);
        let cache_dir = cache_path.parent().unwrap_or_else(|| Path::new("."));
        tempfile::tempfile_in(cache_dir)
            .map_err(|source| HybridCacheError::Unwritable { dir: cache_dir.display().to_string(), source })?;

        let HdtLayout {
            header_size,
            dictionary_offset,
            dict_shared_offset,
            dict_subjects_offset,
            dict_predicates_offset,
            dict_objects_offset,
            triples_offset,
            bitmap_y_offset,
            bitmap_z_offset,
            sequence_z_offset,
            ..
        } = layout;

        // The triples sections follow each other: bitmap_y, bitmap_z,
        // sequence_y, sequence_z.
        reader.seek(std::io::SeekFrom::Start(bitmap_y_offset))?;
        let bitmap_y = Bitmap::read(&mut reader)?;
        debug_assert_eq!(reader.stream_position()?, bitmap_z_offset);
        let bitmap_z = Bitmap::read(&mut reader)?;
        let sequence_y = Sequence::read(&mut reader)?;
        debug_assert_eq!(reader.stream_position()?, sequence_z_offset);
        let sequence_z = Sequence::read(&mut reader)?;
        let adjlist_z = AdjList::new(sequence_z, bitmap_z);

        let triples_bitmap = TriplesBitmap::new(layout.order.clone(), &sequence_y, bitmap_y, adjlist_z);
        drop(sequence_y); // ~156 MB freed; not referenced again after wavelet build

        // Prepare a temporary cache file in the same directory, then atomically
        // rename it onto the final cache path once writing is complete. This
        // ensures readers (which may have the cache mmaped) never see a partial
        // file: a fresh inode appears under the final name, leaving any stale
        // mapping pointing at the old inode until it is dropped.
        let mut tmp_cache = tempfile::NamedTempFile::new_in(cache_dir)?;
        let tmp_cache_path = tmp_cache.path().to_path_buf();
        let mut writer = BufWriter::new(tmp_cache.as_file_mut());

        // Create ControlInfo with metadata in properties
        let mut properties = BTreeMap::new();
        properties.insert("order".to_owned(), (triples_bitmap.order.clone() as u8).to_string());
        properties.insert("numTriples".to_owned(), triples_bitmap.adjlist_z.len().to_string());
        properties.insert("headerSize".to_owned(), header_size.to_string());
        properties.insert(FINGERPRINT_KEY.to_owned(), layout.fingerprint_hex());
        let control_info =
            ControlInfo { control_type: ControlType::Index, format: CACHE_FORMAT.to_owned(), properties };

        // Write ControlInfo
        control_info.write(&mut writer)?;

        // Write wavelet_y using bincode
        bincode::serde::encode_into_std_write(
            &triples_bitmap.wavelet_y,
            &mut writer,
            bincode::config::standard(),
        )?;

        // Write all HDT file offsets
        writer.write_all(&bitmap_y_offset.to_le_bytes())?;
        writer.write_all(&bitmap_z_offset.to_le_bytes())?;
        writer.write_all(&sequence_z_offset.to_le_bytes())?;
        writer.write_all(&dictionary_offset.to_le_bytes())?;
        writer.write_all(&dict_shared_offset.to_le_bytes())?;
        writer.write_all(&dict_subjects_offset.to_le_bytes())?;
        writer.write_all(&dict_predicates_offset.to_le_bytes())?;
        writer.write_all(&dict_objects_offset.to_le_bytes())?;
        writer.write_all(&triples_offset.to_le_bytes())?;

        // Build rank indices for all three bitmaps. Each call pops through
        // the u64 words of the bitmap once, so total cost is ~3 sequential
        // scans — far smaller than the wavelet build that already ran.
        let bitmap_y_rank_index_words =
            build_rank_index(triples_bitmap.bitmap_y.inner().dict.bit_vector().words());
        let bitmap_z_rank_index_words =
            build_rank_index(triples_bitmap.adjlist_z.bitmap.inner().dict.bit_vector().words());
        let op_index_bitmap_rank_index_words =
            build_rank_index(triples_bitmap.op_index.bitmap.inner().dict.bit_vector().words());

        // Compute layout: after the 9 HDT offsets we write 4 more u64s
        // (three rank-index offsets plus the op_index_bitmap offset), then
        // the three rank-index byte arrays, then the op_index bitmap +
        // sequence. Everything downstream of this point is positionally
        // derived, not streamed, because readers need the rank index
        // offsets up-front.
        let header_end = writer.stream_position()?;
        let rank_header_bytes: u64 = 4 * 8;
        let bitmap_y_rank_index_offset = header_end + rank_header_bytes;
        let bitmap_y_rank_index_bytes = (bitmap_y_rank_index_words.len() * 8) as u64;
        let bitmap_z_rank_index_offset = bitmap_y_rank_index_offset + bitmap_y_rank_index_bytes;
        let bitmap_z_rank_index_bytes = (bitmap_z_rank_index_words.len() * 8) as u64;
        let op_index_bitmap_rank_index_offset = bitmap_z_rank_index_offset + bitmap_z_rank_index_bytes;
        let op_index_bitmap_rank_index_bytes = (op_index_bitmap_rank_index_words.len() * 8) as u64;
        let op_index_bitmap_offset = op_index_bitmap_rank_index_offset + op_index_bitmap_rank_index_bytes;

        // Write the 4 cache-file offsets. Their positions inside the cache
        // file are now fixed and recoverable by any reader.
        writer.write_all(&bitmap_y_rank_index_offset.to_le_bytes())?;
        writer.write_all(&bitmap_z_rank_index_offset.to_le_bytes())?;
        writer.write_all(&op_index_bitmap_rank_index_offset.to_le_bytes())?;
        writer.write_all(&op_index_bitmap_offset.to_le_bytes())?;

        // Sanity-check that we're about to write the rank indices at the
        // offset we promised readers they'd live at.
        debug_assert_eq!(writer.stream_position()?, bitmap_y_rank_index_offset);

        for word in &bitmap_y_rank_index_words {
            writer.write_all(&word.to_le_bytes())?;
        }
        debug_assert_eq!(writer.stream_position()?, bitmap_z_rank_index_offset);

        for word in &bitmap_z_rank_index_words {
            writer.write_all(&word.to_le_bytes())?;
        }
        debug_assert_eq!(writer.stream_position()?, op_index_bitmap_rank_index_offset);

        for word in &op_index_bitmap_rank_index_words {
            writer.write_all(&word.to_le_bytes())?;
        }
        debug_assert_eq!(writer.stream_position()?, op_index_bitmap_offset);

        // Write op_index.bitmap, then op_index.sequence.
        triples_bitmap.op_index.bitmap.inner().write(&mut writer)?;
        triples_bitmap.op_index.sequence.inner().write(&mut writer)?;

        writer.flush()?;
        // Make sure every byte hits the disk before we swing the rename.
        // Without sync_all() a crash between rename and journal commit could
        // leave the new inode visible but empty.
        drop(writer);
        tmp_cache.as_file().sync_all()?;

        // Atomic publish: persist the temp file onto the final cache path.
        let cache_file = tmp_cache.persist(&cache_path).map_err(|error| HybridCacheError::Rename {
            tmp: tmp_cache_path.display().to_string(),
            final_path: cache_path.display().to_string(),
            source: error.error,
        })?;

        // Create and return the cache structure
        let cache = Self {
            control_info,
            wavelet_y: triples_bitmap.wavelet_y.clone(),
            bitmap_y_offset,
            bitmap_z_offset,
            sequence_z_offset,
            dictionary_offset,
            dict_shared_offset,
            dict_subjects_offset,
            dict_predicates_offset,
            dict_objects_offset,
            triples_offset,
            bitmap_y_rank_index_offset,
            bitmap_z_rank_index_offset,
            op_index_bitmap_rank_index_offset,
            op_index_bitmap_offset,
        };

        debug!("Cache generated and saved to: {}", cache_path.display());
        debug!("{cache:#?}");
        Ok((cache, cache_file))
    }

    /// Read cache from file, returning the cache structure and the offset to the OpIndex data
    ///
    /// # Returns
    /// Returns a tuple `(HybridCache, u64)` where:
    /// - `HybridCache`: The loaded cache with in-memory structures (wavelet_y only)
    /// - `u64`: File offset in the cache file where the OpIndex data begins (bitmap then sequence).
    ///   Callers can use this offset to construct both bitmap and sequence accessors.
    ///
    /// The cache is not checked against any HDT file; [`Self::from_hdt_path`] does that.
    pub fn read_from_file<P: AsRef<Path>>(path: P) -> HybridCacheResult<(Self, u64)> {
        let cache = Self::read_from_bytes(&map_file(&File::open(path)?)?)?;
        let op_index_bitmap_offset = cache.op_index_bitmap_offset;
        Ok((cache, op_index_bitmap_offset))
    }

    /// Reads a cache from `bytes`, the contents of a cache file, without
    /// checking it against any HDT file.
    fn read_from_bytes(bytes: &[u8]) -> HybridCacheResult<Self> {
        let mut reader = std::io::Cursor::new(bytes);
        let reader = &mut reader;
        // Read and verify ControlInfo
        let control_info = ControlInfo::read(reader)?;
        check_kind(&control_info)?;

        // Decode wavelet_y straight from the bytes. From a slice, bincode
        // decodes each integer in place; from a reader, it copies each one
        // out through read_exact, whose cost depends on how the compiler
        // happens to inline it.
        let start = usize::try_from(reader.position()).map_err(std::io::Error::other)?;
        let (wavelet_y, decoded): (WT, usize) =
            bincode::serde::decode_from_slice(&bytes[start..], bincode::config::standard())?;
        reader.set_position(u64::try_from(start + decoded).map_err(std::io::Error::other)?);

        // Read HDT file offsets
        let mut bitmap_y_offset_bytes = [0u8; 8];
        reader.read_exact(&mut bitmap_y_offset_bytes)?;
        let bitmap_y_offset = u64::from_le_bytes(bitmap_y_offset_bytes);

        let mut bitmap_z_offset_bytes = [0u8; 8];
        reader.read_exact(&mut bitmap_z_offset_bytes)?;
        let bitmap_z_offset = u64::from_le_bytes(bitmap_z_offset_bytes);

        let mut sequence_z_offset_bytes = [0u8; 8];
        reader.read_exact(&mut sequence_z_offset_bytes)?;
        let sequence_z_offset = u64::from_le_bytes(sequence_z_offset_bytes);

        let mut dictionary_offset_bytes = [0u8; 8];
        reader.read_exact(&mut dictionary_offset_bytes)?;
        let dictionary_offset = u64::from_le_bytes(dictionary_offset_bytes);

        let mut dict_shared_offset_bytes = [0u8; 8];
        reader.read_exact(&mut dict_shared_offset_bytes)?;
        let dict_shared_offset = u64::from_le_bytes(dict_shared_offset_bytes);

        let mut dict_subjects_offset_bytes = [0u8; 8];
        reader.read_exact(&mut dict_subjects_offset_bytes)?;
        let dict_subjects_offset = u64::from_le_bytes(dict_subjects_offset_bytes);

        let mut dict_predicates_offset_bytes = [0u8; 8];
        reader.read_exact(&mut dict_predicates_offset_bytes)?;
        let dict_predicates_offset = u64::from_le_bytes(dict_predicates_offset_bytes);

        let mut dict_objects_offset_bytes = [0u8; 8];
        reader.read_exact(&mut dict_objects_offset_bytes)?;
        let dict_objects_offset = u64::from_le_bytes(dict_objects_offset_bytes);

        let mut triples_offset_bytes = [0u8; 8];
        reader.read_exact(&mut triples_offset_bytes)?;
        let triples_offset = u64::from_le_bytes(triples_offset_bytes);

        // Read the 4 cache-file offsets: three rank index offsets and the
        // op_index_bitmap offset. These must match the positions computed
        // by write_cache_from_hdt_file.
        let mut buf = [0u8; 8];
        reader.read_exact(&mut buf)?;
        let bitmap_y_rank_index_offset = u64::from_le_bytes(buf);
        reader.read_exact(&mut buf)?;
        let bitmap_z_rank_index_offset = u64::from_le_bytes(buf);
        reader.read_exact(&mut buf)?;
        let op_index_bitmap_rank_index_offset = u64::from_le_bytes(buf);
        reader.read_exact(&mut buf)?;
        let op_index_bitmap_offset = u64::from_le_bytes(buf);

        let cache = Self {
            control_info,
            wavelet_y,
            bitmap_y_offset,
            bitmap_z_offset,
            sequence_z_offset,
            dictionary_offset,
            dict_shared_offset,
            dict_subjects_offset,
            dict_predicates_offset,
            dict_objects_offset,
            triples_offset,
            bitmap_y_rank_index_offset,
            bitmap_z_rank_index_offset,
            op_index_bitmap_rank_index_offset,
            op_index_bitmap_offset,
        };

        Ok(cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Hdt;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// A cache for `tests/resources/snikmeta.hdt` as written before
    /// fingerprints were added (by commit 919c725).
    const CACHE_WITHOUT_FINGERPRINT: &str = "tests/resources/snikmeta.v5-cache-without-fingerprint";

    /// A uniquely named temporary directory, removed on drop.
    struct TestDir(PathBuf);

    impl TestDir {
        fn new(test_name: &str) -> Self {
            let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir()
                .join(format!("hdt-hybrid-cache-test-{test_name}-{}-{unique}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self, file_name: &str) -> PathBuf {
            self.0.join(file_name)
        }

        /// Copies `tests/resources/snikmeta.hdt` into the directory, returning its path there.
        fn snikmeta(&self) -> PathBuf {
            let path = self.path("snikmeta.hdt");
            std::fs::copy("tests/resources/snikmeta.hdt", &path).unwrap();
            path
        }

        /// Makes the directory read-only. Returns false, leaving it writable,
        /// if that doesn't stop this process from writing to it, as happens
        /// when running as root.
        #[cfg(unix)]
        fn make_read_only(&self) -> bool {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o555)).unwrap();
            if tempfile::tempfile_in(&self.0).is_ok() {
                self.make_writable();
                return false;
            }
            true
        }

        #[cfg(unix)]
        fn make_writable(&self) {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            #[cfg(unix)]
            self.make_writable();
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Writes an HDT of `n` triples `<s{i}> <p> <o{(i + shift) % n}>`. For a
    /// given `n`, every `shift` gives the same dictionary and the same section
    /// sizes: only the objects of the triples differ.
    #[cfg(feature = "nt")]
    fn write_rotated_hdt(path: &Path, n: usize, shift: usize) -> TestResult {
        let triples = (0..n).map(|i| {
            [
                format!("http://example.org/s{i}"),
                "http://example.org/p".to_owned(),
                format!("http://example.org/o{}", (i + shift) % n),
            ]
        });
        let hdt = Hdt::from_triples(triples, "http://example.org/dataset")?;
        let mut writer = BufWriter::new(File::create(path)?);
        hdt.write(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn sorted<T: Ord>(items: impl Iterator<Item = T>) -> Vec<T> {
        let mut items: Vec<T> = items.collect();
        items.sort();
        items
    }

    fn fingerprint_in(cache_path: &Path) -> Result<Option<String>, Box<dyn std::error::Error>> {
        Ok(HybridCache::read_from_file(cache_path)?.0.control_info.get(FINGERPRINT_KEY))
    }

    /// The scan must find each section exactly where the regular readers do.
    #[test]
    fn scan_finds_every_section() -> TestResult {
        use std::io::SeekFrom;
        crate::tests::init();
        let path = Path::new("tests/resources/snikmeta.hdt");
        let layout = HdtLayout::scan_path(path)?;
        let mut reader = BufReader::new(File::open(path)?);

        ControlInfo::read(&mut reader)?;
        let header = crate::header::Header::read(&mut reader)?;
        assert_eq!(header.length as u64, layout.header_size);
        assert_eq!(reader.stream_position()?, layout.dictionary_offset);
        ControlInfo::read(&mut reader)?;
        for (offset, next) in [
            (layout.dict_shared_offset, layout.dict_subjects_offset),
            (layout.dict_subjects_offset, layout.dict_predicates_offset),
            (layout.dict_predicates_offset, layout.dict_objects_offset),
            (layout.dict_objects_offset, layout.triples_offset),
        ] {
            assert_eq!(reader.stream_position()?, offset);
            crate::DictSectPFC::read(&mut reader)?.join().unwrap()?;
            assert_eq!(reader.stream_position()?, next);
        }
        assert_eq!(read_order(&ControlInfo::read(&mut reader)?)?, layout.order);
        assert_eq!(reader.stream_position()?, layout.bitmap_y_offset);
        Bitmap::read(&mut reader)?;
        assert_eq!(reader.stream_position()?, layout.bitmap_z_offset);
        Bitmap::read(&mut reader)?;
        Sequence::read(&mut reader)?;
        assert_eq!(reader.stream_position()?, layout.sequence_z_offset);
        assert_eq!(Sequence::read(&mut reader)?.entries, layout.num_triples);
        assert_eq!(layout.num_triples, 328);
        assert_eq!(reader.stream_position()?, reader.seek(SeekFrom::End(0))?, "the scan should cover the file");

        // The same bytes scan the same through any reader, and the offsets
        // agree with those the previous version recorded in its cache.
        let bytes = std::fs::read(path)?;
        assert_eq!(HdtLayout::scan(&mut std::io::Cursor::new(&bytes[..]))?, layout);
        let (cache, _) = HybridCache::read_from_file(CACHE_WITHOUT_FINGERPRINT)?;
        cache.check(&layout)?;
        Ok(())
    }

    /// A cache that matches its HDT file is used as is, not rebuilt.
    #[test]
    fn valid_cache_is_not_rebuilt() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("valid");
        let hdt_path = dir.snikmeta();
        let cache_path = HybridCache::get_cache_path(&hdt_path);

        HybridCache::from_hdt_path(&hdt_path)?;
        let layout = HdtLayout::scan_path(&hdt_path)?;
        assert_eq!(fingerprint_in(&cache_path)?, Some(layout.fingerprint_hex()));
        let written = std::fs::metadata(&cache_path)?.modified()?;

        HybridCache::from_hdt_path(&hdt_path)?;
        assert_eq!(Hdt::new_hybrid_cache(&hdt_path)?.triples_all().count(), 328);
        assert_eq!(Hdt::read_from_path(&hdt_path)?.triples_all().count(), 328);
        assert_eq!(
            std::fs::metadata(&cache_path)?.modified()?,
            written,
            "the cache should not have been rewritten"
        );
        Ok(())
    }

    /// Replaces the HDT file under a cache with another file and checks that
    /// both loaders answer from the new file, and that the cache was rebuilt
    /// for it.
    #[cfg(feature = "nt")]
    fn check_cache_follows_replaced_hdt(original_n: usize, replacement_n: usize) -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("replaced");
        let hdt_path = dir.path("data.hdt");
        let replacement = dir.path("replacement.hdt");
        write_rotated_hdt(&hdt_path, original_n, 1)?;
        write_rotated_hdt(&replacement, replacement_n, 2)?;
        let replacement_layout = HdtLayout::scan_path(&replacement)?;
        let expected = Hdt::read(BufReader::new(File::open(&replacement)?))?;

        // Build the cache for the original file, then swap the file.
        drop(Hdt::new_hybrid_cache(&hdt_path)?);
        std::fs::rename(&replacement, &hdt_path)?;

        let hybrid = Hdt::new_hybrid_cache(&hdt_path)?;
        let in_memory = Hdt::read_from_path(&hdt_path)?;
        assert_eq!(sorted(hybrid.triples_all()), sorted(expected.triples_all()));
        assert_eq!(sorted(in_memory.triples_all()), sorted(expected.triples_all()));
        // Queries by object are answered from the op-index in the cache.
        for j in 0..replacement_n {
            let object = format!("http://example.org/o{j}");
            let expected_triples: Vec<_> = expected.triples_with_pattern(None, None, Some(&object)).collect();
            assert_eq!(
                hybrid.triples_with_pattern(None, None, Some(&object)).collect::<Vec<_>>(),
                expected_triples
            );
            assert_eq!(
                in_memory.triples_with_pattern(None, None, Some(&object)).collect::<Vec<_>>(),
                expected_triples
            );
        }
        let cache_path = HybridCache::get_cache_path(&hdt_path);
        assert_eq!(fingerprint_in(&cache_path)?, Some(replacement_layout.fingerprint_hex()));
        Ok(())
    }

    /// Without the fingerprint, the hybrid loader answered from the previous
    /// file's op-index: same layout, wrong objects.
    #[cfg(feature = "nt")]
    #[test]
    fn cache_follows_hdt_replaced_with_same_layout() -> TestResult {
        let dir = TestDir::new("same-layout");
        let (a, b) = (dir.path("a.hdt"), dir.path("b.hdt"));
        write_rotated_hdt(&a, 200, 1)?;
        write_rotated_hdt(&b, 200, 2)?;
        let (a, b) = (HdtLayout::scan_path(&a)?, HdtLayout::scan_path(&b)?);
        assert_ne!(a.fingerprint, b.fingerprint);
        assert_eq!(HdtLayout { fingerprint: 0, ..a }, HdtLayout { fingerprint: 0, ..b }, "layouts should match");
        check_cache_follows_replaced_hdt(200, 200)
    }

    /// Without the layout check, loading failed on reading sections at the
    /// previous file's offsets.
    #[cfg(feature = "nt")]
    #[test]
    fn cache_follows_hdt_replaced_with_different_layout() -> TestResult {
        check_cache_follows_replaced_hdt(200, 300)
    }

    #[test]
    fn cache_without_fingerprint_is_rebuilt() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("upgrade");
        let hdt_path = dir.snikmeta();
        let cache_path = HybridCache::get_cache_path(&hdt_path);
        std::fs::copy(CACHE_WITHOUT_FINGERPRINT, &cache_path)?;

        HybridCache::from_hdt_path(&hdt_path)?;
        assert_eq!(fingerprint_in(&cache_path)?, Some(HdtLayout::scan_path(&hdt_path)?.fingerprint_hex()));
        assert_eq!(Hdt::new_hybrid_cache(&hdt_path)?.triples_all().count(), 328);
        Ok(())
    }

    /// Where a cache without a fingerprint can't be replaced, it is used as
    /// long as its layout matches.
    #[cfg(unix)]
    #[test]
    fn cache_without_fingerprint_is_kept_when_read_only() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("keep");
        let hdt_path = dir.snikmeta();
        let cache_path = HybridCache::get_cache_path(&hdt_path);
        std::fs::copy(CACHE_WITHOUT_FINGERPRINT, &cache_path)?;
        if !dir.make_read_only() {
            return Ok(()); // running as root: the directory can't be made read-only
        }

        HybridCache::from_hdt_path(&hdt_path)?;
        let hybrid = Hdt::new_hybrid_cache(&hdt_path)?;
        assert_eq!(sorted(hybrid.triples_all()), sorted(crate::hdt::tests::snikmeta()?.triples_all()));
        assert_eq!(std::fs::read(&cache_path)?, std::fs::read(CACHE_WITHOUT_FINGERPRINT)?);
        Ok(())
    }

    /// Without a cache, and with no way to write one, the hybrid loader fails
    /// with a cache error while the in-memory loader reads the file without.
    #[cfg(unix)]
    #[test]
    fn read_only_directory_without_cache() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("read-only");
        let hdt_path = dir.snikmeta();
        if !dir.make_read_only() {
            return Ok(()); // running as root: the directory can't be made read-only
        }

        assert!(matches!(HybridCache::from_hdt_path(&hdt_path), Err(HybridCacheError::Unwritable { .. })));
        assert!(matches!(
            Hdt::new_hybrid_cache(&hdt_path),
            Err(crate::hdt::Error::Cache(HybridCacheError::Unwritable { .. }))
        ));
        assert_eq!(Hdt::read_from_path(&hdt_path)?.triples_all().count(), 328);
        Ok(())
    }

    /// An HDT file without triples can't have a cache: the hybrid loader
    /// fails with a cache error, and the in-memory loader reads the file
    /// without one.
    #[cfg(feature = "nt")]
    #[test]
    fn empty_hdt_has_no_hybrid_cache() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("empty");
        let nt_path = dir.path("empty.nt");
        std::fs::write(&nt_path, "")?;
        let hdt_path = dir.path("empty.hdt");
        let mut writer = BufWriter::new(File::create(&hdt_path)?);
        Hdt::read_nt(&nt_path)?.write(&mut writer)?;
        writer.flush()?;

        assert!(matches!(
            Hdt::new_hybrid_cache(&hdt_path),
            Err(crate::hdt::Error::Cache(HybridCacheError::EmptyHdt))
        ));
        assert_eq!(Hdt::read_from_path(&hdt_path)?.triples_all().count(), 0);
        Ok(())
    }

    /// A stale cache that can't be rebuilt leaves the hybrid loader failing
    /// with a cache error, and the in-memory loader reading the file without.
    #[cfg(all(unix, feature = "nt"))]
    #[test]
    fn stale_cache_in_read_only_directory() -> TestResult {
        crate::tests::init();
        let dir = TestDir::new("stale-read-only");
        let hdt_path = dir.path("data.hdt");
        let replacement = dir.path("replacement.hdt");
        write_rotated_hdt(&hdt_path, 200, 1)?;
        write_rotated_hdt(&replacement, 200, 2)?;
        HybridCache::from_hdt_path(&hdt_path)?;
        std::fs::rename(&replacement, &hdt_path)?;
        if !dir.make_read_only() {
            return Ok(()); // running as root: the directory can't be made read-only
        }

        assert!(matches!(
            Hdt::new_hybrid_cache(&hdt_path),
            Err(crate::hdt::Error::Cache(HybridCacheError::Unwritable { .. }))
        ));
        let expected = Hdt::read(BufReader::new(File::open(&hdt_path)?))?;
        let object = "http://example.org/o7";
        assert_eq!(
            Hdt::read_from_path(&hdt_path)?.triples_with_pattern(None, None, Some(object)).collect::<Vec<_>>(),
            expected.triples_with_pattern(None, None, Some(object)).collect::<Vec<_>>()
        );
        Ok(())
    }

    /// Copy the snikmeta test HDT into a temp directory keyed on the test
    /// name and current pid+timestamp so that concurrent tests cannot
    /// collide on the same cache file.
    fn setup_isolated_hdt(test_name: &str) -> Result<(PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let test_dir = std::env::temp_dir()
            .join(format!("hdt-hybrid-cache-test-{test_name}-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&test_dir)?;

        let hdt_path = test_dir.join("snikmeta.hdt");
        std::fs::copy("tests/resources/snikmeta.hdt", &hdt_path)?;
        let cache_path = HybridCache::get_cache_path(&hdt_path);
        Ok((test_dir, hdt_path, cache_path))
    }

    #[test]
    fn test_from_hdt_path() -> Result<(), Box<dyn std::error::Error>> {
        crate::tests::init();
        let (test_dir, hdt_path, cache_path) = setup_isolated_hdt("single")?;
        let _ = std::fs::remove_file(&cache_path);

        println!("\n=== Test 1: First call (should generate cache) ===");
        let (cache1, offset1) = HybridCache::from_hdt_path(&hdt_path)?;
        assert!(cache_path.exists(), "Cache file should be created");
        println!("Cache size: {} bytes", std::fs::metadata(&cache_path)?.len());

        println!("\n=== Test 2: Second call (should load existing cache) ===");
        let (cache2, offset2) = HybridCache::from_hdt_path(&hdt_path)?;

        // Verify both caches are identical
        assert_eq!(cache1.order()? as u8, cache2.order()? as u8);
        assert_eq!(cache1.wavelet_y.len(), cache2.wavelet_y.len());
        assert_eq!(cache1.bitmap_y_offset, cache2.bitmap_y_offset);
        assert_eq!(cache1.bitmap_z_offset, cache2.bitmap_z_offset);
        assert_eq!(cache1.sequence_z_offset, cache2.sequence_z_offset);
        assert_eq!(offset1, offset2, "OpIndex offsets should match");

        println!("\nBoth caches are identical!");

        std::fs::remove_dir_all(test_dir)?;
        Ok(())
    }

    /// Hammer `from_hdt_path` from many threads with no preexisting cache.
    /// All workers should converge on a single valid cache without panics,
    /// torn writes, or duplicate generation racing.
    #[test]
    fn test_from_hdt_path_parallel_threads() -> Result<(), Box<dyn std::error::Error>> {
        crate::tests::init();
        let (test_dir, hdt_path, cache_path) = setup_isolated_hdt("parallel")?;
        let _ = std::fs::remove_file(&cache_path);

        let workers = 8_usize;
        let barrier = Arc::new(Barrier::new(workers));
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let path = hdt_path.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || -> Result<(), String> {
                barrier.wait();
                HybridCache::from_hdt_path(&path).map(|_| ()).map_err(|e| e.to_string())
            }));
        }

        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    return Err(std::io::Error::other(format!(
                        "hybrid cache worker failed while loading cache: {e}"
                    ))
                    .into());
                }
                Err(_) => {
                    return Err(std::io::Error::other("hybrid cache worker thread panicked").into());
                }
            }
        }

        assert!(cache_path.exists(), "cache should exist after concurrent loads");
        std::fs::remove_dir_all(test_dir)?;
        Ok(())
    }

    #[test]
    fn test_from_hdt_path_thread_name_with_path_unsafe_chars() -> Result<(), Box<dyn std::error::Error>> {
        crate::tests::init();
        let (test_dir, hdt_path, cache_path) = setup_isolated_hdt("thread-name")?;
        let _ = std::fs::remove_file(&cache_path);

        let handle = thread::Builder::new().name("hdt::cache::worker".to_owned()).spawn({
            let path = hdt_path.clone();
            move || HybridCache::from_hdt_path(&path).map(|_| ())
        })?;

        handle.join().map_err(|_| std::io::Error::other("hybrid cache worker thread panicked"))??;

        assert!(cache_path.exists(), "cache should exist after named-thread load");
        std::fs::remove_dir_all(test_dir)?;
        Ok(())
    }
}
