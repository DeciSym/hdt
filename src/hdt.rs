#[cfg(feature = "cache")]
use crate::containers::{AdjListGeneric, MmapBitmap, MmapSequence};
use crate::containers::{
    BitmapAccess, ControlInfo, InMemoryBitmap, InMemorySequence, SequenceAccess, bitmap, control_info, sequence,
};
use crate::dict_sect_pfc::DictSectPfcAccess;
#[cfg(feature = "cache")]
use crate::dict_sect_pfc::MmapDictSectPfc;
use crate::four_sect_dict::{self, FourSectDictGeneric, IdKind};
use crate::header::Header;
#[cfg(feature = "cache")]
use crate::triples::hybrid_cache::HybridCacheError;
#[cfg(feature = "cache")]
use crate::triples::{HybridCache, OpIndexGeneric};
use crate::triples::{
    Id, ObjectIter, PredicateIter, PredicateObjectIter, SubjectIter, TripleId, TriplesBitmapGeneric,
};
use crate::{DictSectPFC, FourSectDict, header};
use bytesize::ByteSize;
use log::{debug, error};
use qwt::SelectUnsigned;
#[cfg(feature = "cache")]
use std::fs::File;
use std::iter;
#[cfg(feature = "cache")]
use std::path::Path;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub type Result<T> = core::result::Result<T, Error>;
#[cfg(feature = "nt")]
#[path = "concurrent_interner.rs"]
mod concurrent_interner;
#[cfg(feature = "nt")]
#[path = "nt.rs"]
/// Converting N-Triples to HDT, available only if HDT is built with the experimental `"nt"` feature.
mod nt;
#[cfg(feature = "nt")]
pub use nt::HdtBuilder;

/// Generic representation of an RDF graph loaded from an HDT file.
/// Allows queries by triple patterns.
/// Generic over:
/// - D: Dictionary section type (DictSectPfcAccess)
/// - S: Sequence access type (SequenceAccess)
/// - B: Bitmap access type (BitmapAccess)
#[derive(Debug)]
pub struct HdtGeneric<D: DictSectPfcAccess, S: SequenceAccess, B: BitmapAccess> {
    //global_ci: ControlInfo,
    // header is not necessary for querying but shouldn't waste too much space and we need it for writing in the future, may also make it optional
    header: Header,
    /// representation of dictionary
    pub dict: FourSectDictGeneric<D>,
    /// representation of triples
    pub triples: TriplesBitmapGeneric<S, B>,
    /// Per-predicate triple counts, filled in on first use by
    /// [`predicate_cardinality`](HdtGeneric::predicate_cardinality).
    ///
    /// A loaded graph is immutable, so a predicate's count never changes and is worth keeping
    /// once measured. Indexed by predicate ID, one slot per predicate in the dictionary -- a few
    /// kilobytes even for a graph with thousands of predicates.
    predicate_counts: OnceLock<Box<[AtomicUsize]>>,
}

/// Type alias for the standard in-memory HDT (backward compatible)
pub type Hdt = HdtGeneric<DictSectPFC, InMemorySequence, InMemoryBitmap>;

/// Type alias for the hybrid HDT implementation. All structures except the
/// wavelet tree are mmaped from disk. A single shared `Arc<Mmap>` covers
/// the dictionary, bitmaps and sequence inside the HDT file, while the
/// op-index lives in a second `Arc<Mmap>` over the cache file. The wavelet
/// tree itself is loaded into memory from the cache.
#[cfg(feature = "cache")]
pub type HdtHybrid = HdtGeneric<MmapDictSectPfc, MmapSequence, MmapBitmap>;

type StringTriple = [Arc<str>; 3];

/// How many of a predicate's adjacency runs [`HdtGeneric::cardinality`] measures before
/// extrapolating. Each sample is a wavelet select plus two bitmap selects, so this trades a few
/// microseconds for an estimate that ranks predicates correctly.
const PREDICATE_SAMPLE: usize = 32;

/// How many triples match a triple pattern, as reported by [`HdtGeneric::cardinality`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cardinality {
    /// The number of matching triples, or an approximation of it when `exact` is false.
    pub value: usize,
    /// Whether `value` is the true number of matching triples rather than an approximation.
    ///
    /// A planner that has to choose between two patterns can use an approximation; one that wants
    /// to answer `SELECT (COUNT(*) ...)` from the index alone cannot, and should check this first.
    pub exact: bool,
}

impl Cardinality {
    const fn exact(value: usize) -> Self {
        Self { value, exact: true }
    }

    const fn estimate(value: usize) -> Self {
        Self { value, exact: false }
    }

    /// Pack into one nonzero `usize` so a cache slot can use 0 for "not measured yet".
    const fn encode(self) -> usize {
        ((self.value << 1) | (self.exact as usize)) + 1
    }

    const fn decode(encoded: usize) -> Option<Self> {
        if encoded == 0 {
            return None;
        }
        let encoded = encoded - 1;
        Some(Self { value: encoded >> 1, exact: encoded & 1 == 1 })
    }
}

/// The error type for the `translate_id` method.
#[derive(thiserror::Error, Debug)]
#[error("cannot translate triple ID {t:?} to string triple: {e}")]
pub struct TranslateError {
    #[source]
    e: four_sect_dict::ExtractError,
    t: TripleId,
}

/// The error type for the `new` method.
#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("failed to read HDT control info")]
    ControlInfo(#[from] control_info::Error),
    #[error("failed to read HDT header")]
    Header(#[from] header::Error),
    #[error("failed to read HDT four section dictionary")]
    FourSectDict(#[from] four_sect_dict::Error),
    #[error("failed to read HDT triples section")]
    Triples(#[from] crate::triples::Error),
    #[error("failed to read HDT bitmap")]
    Bitmap(#[from] bitmap::Error),
    #[error("failed to read HDT sequence")]
    Sequence(#[from] sequence::Error),
    #[error("IO Error")]
    Io(#[from] std::io::Error),
    #[cfg(feature = "cache")]
    #[error("failed to load hybrid cache")]
    Cache(#[from] HybridCacheError),
}

/// Generic implementation for all HDT types
impl<D: DictSectPfcAccess, S: SequenceAccess, B: BitmapAccess> HdtGeneric<D, S, B> {
    /// Recursive size in bytes on the heap.
    pub fn size_in_bytes(&self) -> usize {
        self.dict.size_in_bytes() + self.triples.size_in_bytes()
    }

    /// Returns the HDT header.
    pub const fn header(&self) -> &Header {
        &self.header
    }

    /// Returns a mutable HDT header.
    ///
    /// Call [`Self::recompute_header_length`] after mutating the header body so the
    /// serialized header control information stays consistent.
    pub const fn header_mut(&mut self) -> &mut Header {
        &mut self.header
    }

    /// Recomputes the serialized byte length for the current header body.
    ///
    /// This must be called after mutating [`Self::header_mut`], otherwise the
    /// header `length` written into the file will not match the body and the
    /// resulting HDT will fail to round-trip through [`Self::read`].
    pub fn recompute_header_length(&mut self) -> std::io::Result<()> {
        use std::io::Write as _;
        let mut buf = Vec::<u8>::new();
        for triple in &self.header.body {
            writeln!(&mut buf, "{triple}")?;
        }
        self.header.length = buf.len();
        Ok(())
    }

    /// An iterator visiting *all* triples as strings in order.
    /// Using this method with a filter can be inefficient for large graphs,
    /// because the strings are stored in compressed form and must be decompressed and allocated.
    /// Whenever possible, use [`HdtGeneric::triples_with_pattern`] instead.
    /// # Example
    /// ```
    /// fn print_first_triple(hdt: hdt::Hdt) {
    ///     println!("{:?}", hdt.triples_all().next().expect("no triple in the graph"));
    /// }
    /// ```
    pub fn triples_all(&self) -> impl Iterator<Item = StringTriple> + '_ {
        let mut triple_cache = TripleCache::new(self);
        self.triples.into_iter().map(move |ids| triple_cache.translate(ids).unwrap())
    }

    /// Get all subjects with the given property and object (?PO pattern).
    /// Use this over `triples_with_pattern(None,Some(p),Some(o))` if you don't need whole triples.
    /// # Example
    /// Who was born in Leipzig?
    /// ```
    /// fn query(dbpedia: hdt::Hdt) {
    ///     for person in dbpedia.subjects_with_po(
    ///       "http://dbpedia.org/ontology/birthPlace", "http://dbpedia.org/resource/Leipzig") {
    ///       println!("{person:?}");
    ///     }
    /// }
    /// ```
    pub fn subjects_with_po(&self, p: &str, o: &str) -> Box<dyn Iterator<Item = String> + '_> {
        let pid = self.dict.string_to_id(p, IdKind::Predicate);
        let oid = self.dict.string_to_id(o, IdKind::Object);
        // predicate or object not in dictionary, iterator would interpret 0 as variable
        if pid == 0 || oid == 0 {
            return Box::new(iter::empty());
        }
        // needed for extending the lifetime of the parameters into the iterator for error messages
        let p_owned = p.to_owned();
        let o_owned = o.to_owned();
        Box::new(
            PredicateObjectIter::new(&self.triples, pid, oid)
                .map(move |sid| self.dict.id_to_string(sid, IdKind::Subject))
                .filter_map(move |r| {
                    r.map_err(|e| error!("Error on triple with property {p_owned} and object {o_owned}: {e}")).ok()
                }),
        )
    }

    /// Get all triples that fit the given triple patterns, where `None` stands for a variable.
    /// For example, `triples_with_pattern(Some(s), Some(p), None)` answers an SP? pattern.
    /// # Example
    /// What is the capital of the United States of America?
    /// ```
    /// fn query(dbpedia: hdt::Hdt) {
    ///   println!("{:?}", dbpedia.triples_with_pattern(
    ///     Some("http://dbpedia.org/resource/United_States"), Some("http://dbpedia.org/ontology/capital"), None)
    ///     .next().expect("no capital found")[2]);
    /// }
    /// ```
    pub fn triples_with_pattern<'a>(
        &'a self, sp: Option<&str>, pp: Option<&str>, op: Option<&str>,
    ) -> Box<dyn Iterator<Item = StringTriple> + 'a> {
        // Resolve the constant terms to dictionary IDs first. Building the Arc<str> for each bound
        // term is deferred until after this check so that a pattern naming a term absent from the
        // graph returns the empty iterator without allocating any strings.
        let ids: [Option<usize>; 3] =
            [(0, sp), (1, pp), (2, op)].map(|(i, x)| x.map(|x| self.dict.string_to_id(x, IdKind::KINDS[i])));
        // at least one term does not exist in the graph
        if ids.iter().flatten().any(|&id| id == 0) {
            return Box::new(iter::empty());
        }
        let pattern: [Option<(Arc<str>, usize)>; 3] =
            [(0, sp), (1, pp), (2, op)].map(|(i, x)| x.map(|x| (Arc::from(x), ids[i].unwrap())));
        self.triples_with_resolved_pattern(pattern)
    }

    /// Like [`triples_with_pattern`](Self::triples_with_pattern) but taking terms that are already
    /// `Arc<str>`, which are reused rather than re-allocated.
    ///
    /// The `&str` form has to copy every bound term into a fresh `Arc` before it can hand it back
    /// out with each matching triple. That copy is invisible on a single scan but not on a nested
    /// loop join, where a SPARQL engine calls this once per binding of the outer pattern with terms
    /// it is already holding as `Arc<str>` -- there the copy is one allocation per bound term per
    /// probe. Passing the `Arc`s in turns that into a refcount increment.
    /// # Example
    /// ```
    /// use std::sync::Arc;
    /// fn query(dbpedia: hdt::Hdt, subject: Arc<str>) {
    ///   for triple in dbpedia.triples_with_arc_pattern(Some(subject), None, None) {
    ///     println!("{triple:?}");
    ///   }
    /// }
    /// ```
    pub fn triples_with_arc_pattern<'a>(
        &'a self, sp: Option<Arc<str>>, pp: Option<Arc<str>>, op: Option<Arc<str>>,
    ) -> Box<dyn Iterator<Item = StringTriple> + 'a> {
        let resolve = |term: Option<Arc<str>>, kind: IdKind| {
            term.map(|t| {
                let id = self.dict.string_to_id(t.as_ref(), kind);
                (t, id)
            })
        };
        let pattern: [Option<(Arc<str>, usize)>; 3] =
            [resolve(sp, IdKind::Subject), resolve(pp, IdKind::Predicate), resolve(op, IdKind::Object)];
        // at least one term does not exist in the graph
        if pattern.iter().flatten().any(|&(_, id)| id == 0) {
            return Box::new(iter::empty());
        }
        self.triples_with_resolved_pattern(pattern)
    }

    /// Shared body of the two `triples_with_*_pattern` entry points.
    ///
    /// Each bound position arrives as its `Arc<str>` paired with the dictionary ID it resolved to;
    /// callers have already rejected patterns naming a term the graph does not contain, so every ID
    /// here is nonzero.
    fn triples_with_resolved_pattern<'a>(
        &'a self, pattern: [Option<(Arc<str>, usize)>; 3],
    ) -> Box<dyn Iterator<Item = StringTriple> + 'a> {
        // TODO: improve error handling
        let mut cache = TripleCache::new(self);
        match pattern {
            [Some(s), Some(p), Some(o)] => {
                if SubjectIter::with_pattern(&self.triples, [s.1, p.1, o.1]).next().is_some() {
                    Box::new(iter::once([s.0, p.0, o.0]))
                } else {
                    Box::new(iter::empty())
                }
            }
            [Some(s), Some(p), None] => Box::new(
                SubjectIter::with_pattern(&self.triples, [s.1, p.1, 0])
                    .map(move |t| [s.0.clone(), p.0.clone(), cache.get(2, t[2]).unwrap()]),
            ),
            [Some(s), None, Some(o)] => Box::new(
                SubjectIter::with_pattern(&self.triples, [s.1, 0, o.1])
                    .map(move |t| [s.0.clone(), cache.get(1, t[1]).unwrap(), o.0.clone()]),
            ),
            [Some(s), None, None] => Box::new(
                SubjectIter::with_pattern(&self.triples, [s.1, 0, 0])
                    .map(move |t| [s.0.clone(), cache.get(1, t[1]).unwrap(), cache.get(2, t[2]).unwrap()]),
            ),
            [None, Some(p), Some(o)] => Box::new(
                PredicateObjectIter::new(&self.triples, p.1, o.1)
                    .map(move |sid| [cache.get(0, sid).unwrap(), p.0.clone(), o.0.clone()]),
            ),
            [None, Some(p), None] => Box::new(
                PredicateIter::new(&self.triples, p.1)
                    .map(move |t| [cache.get(0, t[0]).unwrap(), p.0.clone(), cache.get(2, t[2]).unwrap()]),
            ),
            [None, None, Some(o)] => Box::new(
                ObjectIter::new(&self.triples, o.1)
                    .map(move |t| [cache.get(0, t[0]).unwrap(), cache.get(1, t[1]).unwrap(), o.0.clone()]),
            ),
            [None, None, None] => Box::new(self.triples_all()),
        }
    }

    /// How many triples match a pattern, and whether that number is exact.
    ///
    /// Answering a triple pattern is a range walk over structures whose extent the index already
    /// knows, so for most patterns the count falls out without reading a single triple. A SPARQL
    /// optimiser needs exactly this: given a basic graph pattern, run the most selective pattern
    /// first. Without it a planner has to guess from the pattern's shape alone, which cannot tell
    /// a predicate occurring three times from one occurring three million times.
    ///
    /// | Pattern | Cost | Exact |
    /// |---|---|---|
    /// | `SPO`, `SP?`, `S??`, `???` | O(1) | yes |
    /// | `??O` | O(1) | yes |
    /// | `?PO` | O(log n) | yes |
    /// | `S?O` | O(1) | no, an upper bound |
    /// | `?P?` | O(1) amortised | only for predicates with few enough adjacency runs to sample in full |
    ///
    /// A pattern naming a term the graph does not contain is exactly zero.
    /// # Example
    /// ```
    /// fn plan(dbpedia: hdt::Hdt) {
    ///   let c = dbpedia.cardinality(None, Some("http://dbpedia.org/ontology/birthPlace"), None);
    ///   println!("about {} triples, exact: {}", c.value, c.exact);
    /// }
    /// ```
    pub fn cardinality(&self, sp: Option<&str>, pp: Option<&str>, op: Option<&str>) -> Cardinality {
        let pattern: [Option<usize>; 3] =
            [(0, sp), (1, pp), (2, op)].map(|(i, x)| x.map(|x| self.dict.string_to_id(x, IdKind::KINDS[i])));
        // A bound term that is not in the dictionary matches nothing, and that is not a guess.
        if pattern.contains(&Some(0)) {
            return Cardinality::exact(0);
        }
        self.cardinality_with_id_pattern(pattern.map(|x| x.unwrap_or(0)))
    }

    /// How many triples carry a given predicate.
    ///
    /// This is the one pattern shape HDT cannot answer in constant time. The wavelet index gives
    /// the number of distinct subject-predicate pairs for a predicate immediately, but each pair
    /// stands for a whole adjacency run, and run lengths vary enormously between predicates: a
    /// `caption` is one per subject, an `actor` a dozen. Scaling the pair count by a graph-wide
    /// average therefore does not merely blur the answer, it *reorders* predicates -- which is
    /// worse than useless to a planner whose only job is to rank them.
    ///
    /// So the run lengths are sampled instead: up to [`PREDICATE_SAMPLE`] pairs spread evenly
    /// across the predicate's occurrences, averaged, and multiplied back out. Spreading rather
    /// than taking a prefix matters because occurrences are in subject order, and subject order
    /// correlates with almost everything in a real graph. When a predicate has no more pairs than
    /// the sample size, every run is visited and the answer is exact.
    fn predicate_cardinality(&self, p: Id) -> Cardinality {
        let cache = self
            .predicate_counts
            .get_or_init(|| (0..=self.dict.predicates.num_strings()).map(|_| AtomicUsize::new(0)).collect());
        if let Some(slot) = cache.get(p)
            && let Some(cached) = Cardinality::decode(slot.load(Ordering::Relaxed))
        {
            return cached;
        }
        let measured = self.measure_predicate_cardinality(p);
        if let Some(slot) = cache.get(p) {
            slot.store(measured.encode(), Ordering::Relaxed);
        }
        measured
    }

    /// The uncached half of [`predicate_cardinality`](Self::predicate_cardinality).
    fn measure_predicate_cardinality(&self, p: Id) -> Cardinality {
        let ts = &self.triples;
        let pairs = PredicateIter::new(ts, p).size_hint().0;
        if pairs == 0 {
            return Cardinality::exact(0);
        }
        let step = pairs.div_ceil(PREDICATE_SAMPLE);
        let mut sampled = 0_usize;
        let mut objects = 0_usize;
        let mut i = 0;
        while i < pairs {
            let Some(pos_y) = ts.wavelet_y.select(p, i) else { break };
            let start = ts.adjlist_z.find(pos_y as Id);
            let end = ts.adjlist_z.last(pos_y as Id);
            objects += end + 1 - start;
            sampled += 1;
            i += step;
        }
        if sampled == 0 {
            return Cardinality::estimate(pairs);
        }
        if sampled == pairs {
            // Every run was visited, so the sum is the count rather than a sample of it.
            return Cardinality::exact(objects);
        }
        Cardinality::estimate(pairs.saturating_mul(objects) / sampled)
    }

    /// [`cardinality`](Self::cardinality) over dictionary IDs, where 0 stands for a variable.
    ///
    /// Callers that already resolved their terms -- a SPARQL engine holding IDs from a previous
    /// pattern, say -- skip the dictionary lookups this way.
    pub fn cardinality_with_id_pattern(&self, pattern: TripleId) -> Cardinality {
        let ts = &self.triples;
        let [s, p, o] = pattern;
        match (s, p, o) {
            // The subject iterator covers SPO, SP?, S??, S?O and ???, and its size hint is exact
            // for all of those but S?O.
            (1.., _, _) | (0, 0, 0) => {
                let (lower, upper) = SubjectIter::with_pattern(ts, [s, p, o]).size_hint();
                match upper {
                    Some(upper) if upper == lower => Cardinality::exact(lower),
                    // S?O: at most one triple per predicate of the subject, and at most one per
                    // occurrence of the object. Both bounds are O(1), so take the tighter.
                    Some(upper) => {
                        Cardinality::estimate(upper.min(self.cardinality_with_id_pattern([0, 0, o]).value))
                    }
                    None => Cardinality::estimate(lower),
                }
            }
            (0, 1.., 1..) => Cardinality::exact(PredicateObjectIter::new(ts, p, o).len()),
            (0, 0, 1..) => Cardinality::exact(ObjectIter::new(ts, o).len()),
            (0, 1.., 0) => self.predicate_cardinality(p),
        }
    }

    /// Get all internal triple IDs that fit the given triple patterns, where `None` stands for a variable.
    /// Used for specific optimizations, call triples_with_pattern instead to get actual string results.
    pub fn triple_ids_with_pattern<'a>(
        &'a self, sp: Option<&str>, pp: Option<&str>, op: Option<&str>,
    ) -> Box<dyn Iterator<Item = TripleId> + 'a> {
        let pattern: [Option<usize>; 3] =
            [(0, sp), (1, pp), (2, op)].map(|(i, x)| x.map(|x| self.dict.string_to_id(x, IdKind::KINDS[i])));
        // fail fast if any constant is 0, meaning missing from the dict
        if pattern.contains(&Some(0)) {
            return Box::new(iter::empty());
        }
        // we did not fail, so all constants are >0 so we transform None values into 0 to signify variables
        let pattern: TripleId = pattern.map(|x| x.unwrap_or(0));
        self.triple_ids_with_id_pattern(pattern)
    }

    /// Get all internal triple IDs that fit the given triple patterns, where 0 stands for a variable.
    /// Used for specific optimizations, call triples_with_pattern instead to get actual string results.
    pub fn triple_ids_with_id_pattern<'a>(&'a self, pattern: TripleId) -> Box<dyn Iterator<Item = TripleId> + 'a> {
        let ts = &self.triples;
        let [s, p, o] = pattern;
        // can't use slice: half_open_range_patterns_in_slices is still unstable, see https://github.com/rust-lang/rust/issues/67264
        match (s, p, o) {
            (1.., _, _) => Box::new(SubjectIter::with_pattern(ts, [s, p, o]).map(move |t| [s, t[1], t[2]])),
            (0, 1.., 1..) => Box::new(PredicateObjectIter::new(ts, p, o).map(move |sid| [sid, p, o])),
            (0, 1.., 0) => Box::new(PredicateIter::new(ts, p).map(move |t| [t[0], p, t[2]])),
            (0, 0, 1..) => Box::new(ObjectIter::new(ts, o).map(move |t| [t[0], t[1], o])),
            (0, 0, 0) => Box::new(self.triples.into_iter()),
        }
    }
}

/// Implementation specific to in-memory Hdt (for reading/writing)
impl Hdt {
    #[deprecated(since = "0.4.0", note = "please use `read` instead")]
    pub fn new<R: std::io::BufRead>(reader: R) -> Result<Self> {
        Self::read(reader)
    }

    /// Creates an immutable HDT instance containing the dictionary and triples from the given reader.
    /// The reader must point to the beginning of the data of an HDT file.
    /// FourSectionDictionary with DictionarySectionPlainFrontCoding and SPO order is the only supported implementation.
    /// The format is specified at <https://www.rdfhdt.org/hdt-binary-format/>, however there are some deviations.
    /// The initial HDT specification at <http://www.w3.org/Submission/2011/03/> is outdated and not supported.
    /// # Example
    /// ```
    /// let file = std::fs::File::open("tests/resources/snikmeta.hdt").expect("error opening file");
    /// let hdt = hdt::Hdt::read(std::io::BufReader::new(file)).unwrap();
    /// ```
    pub fn read<R: std::io::BufRead>(mut reader: R) -> Result<Self> {
        use crate::triples::TriplesBitmap;
        ControlInfo::read(&mut reader)?;
        let header = Header::read(&mut reader)?;
        let unvalidated_dict = FourSectDict::read(&mut reader)?;
        let triples = TriplesBitmap::read_sect(&mut reader)?;
        let dict = unvalidated_dict.validate()?;
        let hdt = Hdt { header, dict, triples, predicate_counts: OnceLock::new() };
        debug!("HDT size in memory {}, details:", ByteSize(hdt.size_in_bytes() as u64));
        debug!("{hdt:#?}");
        Ok(hdt)
    }

    /// Write as N-Triples
    #[cfg(feature = "sophia")]
    pub fn write_nt(&self, write: &mut impl std::io::Write) -> std::io::Result<()> {
        use sophia::api::prelude::TripleSerializer;
        use sophia::turtle::serializer::nt::NTriplesSerializer;
        NTriplesSerializer::new(write).serialize_graph(self).map_err(|e| std::io::Error::other(format!("{e}")))?;
        Ok(())
    }

    /// Creates an immutable HDT instance containing the dictionary and triples from the Path.
    /// Will utilize a custom cached TriplesBitmap file if exists or create one if it does not exist.
    /// The file path must point to the beginning of the data of an HDT file.
    /// FourSectionDictionary with DictionarySectionPlainFrontCoding and SPO order is the only supported implementation.
    /// The format is specified at <https://www.rdfhdt.org/hdt-binary-format/>, however there are some deviations.
    /// The initial HDT specification at <http://www.w3.org/Submission/2011/03/> is outdated and not supported.
    /// # Example
    /// ```
    /// let hdt = hdt::Hdt::read_from_path(std::path::Path::new("tests/resources/snikmeta.hdt")).unwrap();
    /// ```
    #[cfg(feature = "cache")]
    pub fn read_from_path(f: &std::path::Path) -> Result<Self> {
        use crate::containers::{Bitmap, Sequence};
        use crate::triples::hybrid_cache::HdtLayout;
        use crate::triples::{HybridCache, TriplesBitmap};
        use log::warn;
        use std::io::{Seek, SeekFrom};

        // Try to load or create cache. `HybridCache::from_hdt_path` checks an
        // existing cache against the HDT file (section offsets and a
        // fingerprint of the contents) and rebuilds it if they don't match.
        let (cache, _op_index_offset) = match HybridCache::from_hdt_path(f) {
            Ok(result) => result,
            Err(e) => {
                warn!("Failed to load/create cache, falling back to standard read: {e}");
                return Self::read(std::io::BufReader::new(std::fs::File::open(f)?));
            }
        };

        // Parse the HDT file to pick up the header and dictionary. The cache
        // contains byte offsets for the remaining sections.
        let source = std::fs::File::open(f)?;
        let mut reader = std::io::BufReader::new(source);

        // The file at `f` may have been replaced since the cache was checked
        // against it, so check again against the file just opened, and read
        // that file without the cache if they no longer match.
        if let Err(e) = HdtLayout::scan(&mut reader).and_then(|layout| cache.check(&layout)) {
            warn!("Cache does not match {}, falling back to standard read: {e}", f.display());
            reader.rewind()?;
            return Self::read(reader);
        }
        reader.rewind()?;

        // Read and skip global control info
        ControlInfo::read(&mut reader)?;

        // Read header
        let header = Header::read(&mut reader)?;

        // Read dictionary
        let unvalidated_dict = FourSectDict::read(&mut reader)?;
        let dict = unvalidated_dict.validate()?;

        // Read triples using cached offsets and wavelet
        reader.seek(SeekFrom::Start(cache.bitmap_y_offset))?;
        let bitmap_y = Bitmap::read(&mut reader)?;

        reader.seek(SeekFrom::Start(cache.bitmap_z_offset))?;
        let bitmap_z = Bitmap::read(&mut reader)?;

        reader.seek(SeekFrom::Start(cache.sequence_z_offset))?;
        let sequence_z = Sequence::read(&mut reader)?;

        // Build triples from cache
        let order = cache.order()?;
        let adjlist_z = crate::containers::AdjListGeneric::new(
            InMemorySequence::new(sequence_z),
            InMemoryBitmap::new(bitmap_z),
        );

        let triples = TriplesBitmap::from_cache(order, bitmap_y, adjlist_z, cache.wavelet_y);

        let hdt = Hdt { header, dict, triples, predicate_counts: OnceLock::new() };
        debug!("HDT size in memory {}, details:", ByteSize(hdt.size_in_bytes() as u64));
        debug!("{hdt:#?}");
        Ok(hdt)
    }

    /// Creates a hybrid HDT instance that keeps the wavelet tree in memory but
    /// accesses every other structure (dictionary, bitmaps, sequences,
    /// op-index) through memory-mapped files. The HDT file is mapped exactly
    /// once and shared across the dictionary, sequence and bitmap accessors.
    /// The cache file is mapped exactly once and shared across the op-index
    /// accessors.
    ///
    /// # Arguments
    /// * `hdt_path` - Path to the HDT file
    ///
    /// # Returns
    /// Returns an `HdtHybrid` instance, or an error if cache creation/loading fails.
    ///
    /// # Errors
    /// Every failure caused by the cache file is returned as [`Error::Cache`]:
    /// a cache file that can't be read, written or matched to the HDT file, or
    /// an HDT file without triples, which can't have one. [`Hdt::read_from_path`]
    /// doesn't need a usable cache file, so callers can fall back to it on
    /// these errors. Errors that aren't [`Error::Cache`] come from reading the
    /// HDT file itself.
    ///
    /// # Example
    /// ```no_run
    /// use std::path::Path;
    /// let hdt = hdt::Hdt::new_hybrid_cache(Path::new("large_file.hdt")).unwrap();
    /// ```
    #[cfg(feature = "cache")]
    pub fn new_hybrid_cache(hdt_path: &Path) -> Result<HdtHybrid> {
        use crate::triples::hybrid_cache::HdtLayout;

        // Mmap the HDT file once. Every accessor that views the HDT file
        // shares this single Arc<Mmap>.
        let hdt_file = File::open(hdt_path)?;
        let hdt_mmap: Arc<memmap2::Mmap> = Arc::new(unsafe { memmap2::Mmap::map(&hdt_file)? });

        // Load the HybridCache (or create it), along with the cache file it
        // was read from or written to, checked against the layout of the
        // bytes just mapped. Scanning the mapping, rather than the file,
        // costs no system calls.
        let layout = HdtLayout::scan(&mut std::io::Cursor::new(&hdt_mmap[..]))?;
        let (cache, cache_file) = HybridCache::load_or_create(hdt_path, &layout)?;
        // A cache built just now was built from the file at `hdt_path`, which
        // may have been replaced since it was mapped, so check it here too.
        cache.check(&layout)?;
        let op_index_bitmap_offset = cache.op_index_bitmap_offset;

        // Mmap the cache file once, through the handle the cache was read
        // from, so the mapping holds that cache even if it has been replaced
        // on disk since. Every accessor that views the cache file shares this
        // single Arc<Mmap>: the three rank indices, the op-index bitmap, and
        // the op-index sequence. Errors from here on that involve the cache
        // file are cache errors, as the documentation of this function
        // promises, so that callers can load the HDT file without it.
        let cache_mmap: Arc<memmap2::Mmap> =
            Arc::new(unsafe { memmap2::Mmap::map(&cache_file) }.map_err(HybridCacheError::Io)?);

        // Read header by walking a Cursor over the start of the HDT mmap.
        // We never need to seek the file again — every other section is
        // found via the cached offsets.
        let mut reader = std::io::Cursor::new(&hdt_mmap[..]);
        ControlInfo::read(&mut reader)?;
        let header = Header::read(&mut reader)?;

        // Build the dictionary from the shared HDT mmap.
        let dict = FourSectDictGeneric::from_mmap(
            Arc::clone(&hdt_mmap),
            cache.dict_shared_offset,
            cache.dict_subjects_offset,
            cache.dict_predicates_offset,
            cache.dict_objects_offset,
        )?;

        // Sequences don't need rank indices (rank/select are bitmap ops).
        let sequence_z = MmapSequence::from_mmap(Arc::clone(&hdt_mmap), cache.sequence_z_offset)?;

        // Bitmaps DO need rank indices. Each bitmap's data lives in the
        // HDT mmap; its rank index lives in the cache mmap.
        let bitmap_z = MmapBitmap::from_mmap_with_rank_index(
            Arc::clone(&hdt_mmap),
            cache.bitmap_z_offset,
            Arc::clone(&cache_mmap),
            cache.bitmap_z_rank_index_offset,
        )
        .map_err(HybridCacheError::Io)?;
        let bitmap_y = MmapBitmap::from_mmap_with_rank_index(
            Arc::clone(&hdt_mmap),
            cache.bitmap_y_offset,
            Arc::clone(&cache_mmap),
            cache.bitmap_y_rank_index_offset,
        )
        .map_err(HybridCacheError::Io)?;
        let adjlist_z = AdjListGeneric::new(sequence_z, bitmap_z);

        // The op-index bitmap lives in the cache file; its rank index also
        // lives in the cache file. Both Arcs point at the same mmap.
        let op_index_bitmap = MmapBitmap::from_mmap_with_rank_index(
            Arc::clone(&cache_mmap),
            op_index_bitmap_offset,
            Arc::clone(&cache_mmap),
            cache.op_index_bitmap_rank_index_offset,
        )
        .map_err(HybridCacheError::Io)?;
        let op_index_sequence_offset = op_index_bitmap_offset + op_index_bitmap.serialized_size_bytes() as u64;
        let op_index_sequence =
            MmapSequence::from_mmap(cache_mmap, op_index_sequence_offset).map_err(HybridCacheError::Io)?;
        let op_index = OpIndexGeneric::new(op_index_sequence, op_index_bitmap);

        let order = cache.order()?;
        let triples = TriplesBitmapGeneric::from_components(order, bitmap_y, adjlist_z, op_index, cache.wavelet_y)
            .map_err(HybridCacheError::Triples)?;

        let hdt = HdtHybrid { header, dict, triples, predicate_counts: OnceLock::new() };
        debug!("HDT Hybrid size in memory {}, details:", ByteSize(hdt.size_in_bytes() as u64));
        debug!("{hdt:#?}");
        Ok(hdt)
    }

    pub fn write(&self, write: &mut impl std::io::Write) -> Result<()> {
        ControlInfo::global().write(write)?;
        self.header.write(write)?;
        self.dict.write(write)?;
        self.triples.write(write)?;
        write.flush()?;
        Ok(())
    }
}

/// A TripleCache stores the `Arc<str>` of the last returned triple
#[derive(Clone, Debug)]
struct TripleCache<'a, D: DictSectPfcAccess, S: SequenceAccess, B: BitmapAccess> {
    hdt: &'a HdtGeneric<D, S, B>,
    tid: TripleId,
    arc: [Option<Arc<str>>; 3],
    /// Reusable scratch buffer for front-coding decompression, so translating a term is a single
    /// `Arc` allocation rather than a fresh `Vec` + `String` + `Arc` per call.
    buf: Vec<u8>,
}

impl<'a, D: DictSectPfcAccess, S: SequenceAccess, B: BitmapAccess> TripleCache<'a, D, S, B> {
    /// Build a new [`TripleCache`] for the given [`HdtGeneric`]
    const fn new(hdt: &'a HdtGeneric<D, S, B>) -> Self {
        TripleCache { hdt, tid: [0; 3], arc: [None, None, None], buf: Vec::new() }
    }

    /// Translate a triple of indexes into a triple of strings.
    fn translate(&mut self, t: TripleId) -> core::result::Result<StringTriple, TranslateError> {
        // refactor when try_map for arrays becomes stable
        Ok([
            self.get(0, t[0]).map_err(|e| TranslateError { e, t })?,
            self.get(1, t[1]).map_err(|e| TranslateError { e, t })?,
            self.get(2, t[2]).map_err(|e| TranslateError { e, t })?,
        ])
    }

    fn get(&mut self, pos: usize, id: Id) -> core::result::Result<Arc<str>, four_sect_dict::ExtractError> {
        debug_assert!(id != 0);
        debug_assert!(pos < 3);
        if self.tid[pos] == id {
            Ok(self.arc[pos].as_ref().unwrap().clone())
        } else {
            let hdt = self.hdt;
            let ret = hdt.dict.id_to_arc(id, IdKind::KINDS[pos], &mut self.buf)?;
            self.arc[pos] = Some(ret.clone());
            self.tid[pos] = id;
            Ok(ret)
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::containers::BitmapAccess;
    use crate::tests::init;
    use color_eyre::Result;
    use fs_err::File;
    use pretty_assertions::{assert_eq, assert_ne};

    /// reusable test HDT read from SNIK Meta test HDT file
    pub fn snikmeta() -> Result<Hdt> {
        let filename = "tests/resources/snikmeta.hdt";
        let file = File::open(filename)?;
        Ok(Hdt::read(std::io::BufReader::new(file))?)
    }

    #[test]
    fn write() -> Result<()> {
        init();
        let hdt = snikmeta()?;
        snikmeta_check(&hdt)?;
        let mut buf = Vec::new();
        hdt.write(&mut buf)?;
        const CRC: crc::Crc<u32> = crc::Crc::<u32>::new(&crc::CRC_32_ISCSI);
        let crc = CRC.checksum(&buf);
        let hdt2 = Hdt::read(std::io::Cursor::new(buf.clone()))?;
        snikmeta_check(&hdt2)?;
        // Regression for #130: the same graph must serialize to the same bytes for archival.
        for _ in 0..3 {
            buf.clear();
            hdt2.write(&mut buf)?;
            assert_eq!(crc, CRC.checksum(&buf), "checksum differs between serializations");
        }
        Ok(())
    }

    /// Every pattern shape, checked against the number of triples actually produced.
    ///
    /// Exact shapes must match on the nose; the two approximate shapes only have to bracket the
    /// truth in the direction they claim, since an estimate that is merely close is still a usable
    /// planning input but one that is wrong in the wrong direction is not.
    #[test]
    fn cardinality_matches_iteration() -> Result<()> {
        init();
        let hdt = snikmeta()?;
        let s = "http://www.snik.eu/ontology/meta/хобби-N-0";
        let p = "http://www.w3.org/2000/01/rdf-schema#label";
        let o = "\"ХОББИ\"@ru";

        let exact_patterns = [
            (Some(s), Some(p), Some(o)),
            (Some(s), Some(p), None),
            (Some(s), None, None),
            (None, Some(p), Some(o)),
            (None, None, Some(o)),
            (None, None, None),
        ];
        for (sp, pp, op) in exact_patterns {
            let counted = hdt.triples_with_pattern(sp, pp, op).count();
            let c = hdt.cardinality(sp, pp, op);
            assert!(c.exact, "pattern {sp:?} {pp:?} {op:?} should report an exact cardinality");
            assert_eq!(c.value, counted, "pattern {sp:?} {pp:?} {op:?}");
        }

        // S?O is an upper bound.
        let counted = hdt.triples_with_pattern(Some(s), None, Some(o)).count();
        let c = hdt.cardinality(Some(s), None, Some(o));
        assert!(!c.exact);
        assert!(c.value >= counted, "S?O estimate {} is below the true count {counted}", c.value);

        // ?P? is exact when every adjacency run fits in the sample and extrapolated otherwise. An
        // extrapolation still has to be within an order of magnitude to be worth calling an
        // estimate, since its whole job is to rank predicates against each other.
        let counted = hdt.triples_with_pattern(None, Some(p), None).count();
        let c = hdt.cardinality(None, Some(p), None);
        if c.exact {
            assert_eq!(c.value, counted, "?P? claimed an exact count that is wrong");
        } else {
            assert!(
                c.value * 10 >= counted && counted * 10 >= c.value,
                "?P? estimate {} is more than 10x off the true count {counted}",
                c.value
            );
        }

        // A term the graph does not contain is exactly nothing, in every position.
        let missing = "http://example.org/not-in-this-graph";
        for (sp, pp, op) in [(Some(missing), None, None), (None, Some(missing), None), (None, None, Some(missing))]
        {
            let c = hdt.cardinality(sp, pp, op);
            assert!(c.exact);
            assert_eq!(c.value, 0, "pattern {sp:?} {pp:?} {op:?}");
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "nt")]
    fn header_metadata_can_be_mutated_before_single_write() -> Result<()> {
        use crate::containers::rdf::{Id as RdfId, Term as RdfTerm, Triple as RdfTriple};
        use std::path::Path;

        init();
        let mut hdt = Hdt::read_nt(Path::new("tests/resources/empty.nt"))?;
        let triple = RdfTriple::new(
            RdfId::Named("http://example.org/dataset".to_owned()),
            "https://decisym.ai/de#graphIRI".to_owned(),
            RdfTerm::Id(RdfId::Named("http://example.org/graph".to_owned())),
        );
        hdt.header_mut().body.insert(triple.clone());
        hdt.recompute_header_length()?;

        let mut buf = Vec::<u8>::new();
        hdt.write(&mut buf)?;
        let reloaded = Hdt::read(std::io::Cursor::new(buf))?;

        assert!(reloaded.header().body.contains(&triple));
        Ok(())
    }

    // make sure loading with cache works under different circumstances
    // e.g. clear cache, prexisting cache, stale cache
    #[cfg(feature = "cache")]
    #[test]
    fn cache() -> Result<()> {
        use crate::triples::CACHE_EXT;
        use fs_err::remove_file;
        use std::path::Path;
        init();
        // start with an empty cache
        let filename = "tests/resources/snikmeta.hdt";
        let cachename = format!("{filename}.{CACHE_EXT}");
        let path = Path::new(filename);
        let path_cache = Path::new(&cachename);
        // force fresh cache
        let _ = remove_file(path_cache);
        let hdt1 = Hdt::read_from_path(path)?;
        snikmeta_check(&hdt1)?;
        // now it should be cached
        let hdt2 = Hdt::read_from_path(path)?;
        snikmeta_check(&hdt2)?;
        #[cfg(feature = "nt")]
        {
            // create a cache for an empty HDT
            let path_empty_nt = Path::new("tests/resources/empty.nt");
            // it's empty so we could just pass an empty buffer
            let hdt_empty = Hdt::read_nt(path_empty_nt)?;
            let filename_empty_hdt = "tests/resources/empty.hdt";
            let path_empty_hdt = Path::new(filename_empty_hdt);
            if !path_empty_hdt.exists() {
                let file_empty_hdt = File::create(filename_empty_hdt)?;
                let mut writer = std::io::BufWriter::new(file_empty_hdt);
                hdt_empty.write(&mut writer)?;
            }
            // Empty HDT files don't create a cache (QWT library panics on empty data),
            // so just verify that read_from_path works and falls back to standard read
            let filename_empty_cache = format!("{filename_empty_hdt}.{CACHE_EXT}");
            let path_empty_cache = Path::new(&filename_empty_cache);
            let _ = remove_file(path_empty_cache);
            let hdt_empty_loaded = Hdt::read_from_path(path_empty_hdt)?;
            assert!(hdt_empty_loaded.triples.is_empty(), "empty HDT should have no triples");
            // Cache file should NOT exist for empty HDT
            assert!(!path_empty_cache.exists(), "no cache should be created for empty HDT");

            // Test cache mismatch detection using a valid cache with wrong header size
            // by corrupting the existing snikmeta cache
            let hdt3 = Hdt::read_from_path(path)?;
            snikmeta_check(&hdt3)?;
        }
        Ok(())
    }

    pub fn snikmeta_check(hdt: &Hdt) -> Result<()> {
        let triples = &hdt.triples;
        assert_eq!(triples.bitmap_y.num_ones(), 49, "{:?}", triples.bitmap_y); // one for each subjecct
        //assert_eq!();
        let v: Vec<StringTriple> = hdt.triples_all().collect();
        assert_eq!(v.len(), 328);
        assert_eq!(hdt.dict.shared.num_strings, 43);
        assert_eq!(hdt.dict.subjects.num_strings, 6);
        assert_eq!(hdt.dict.predicates.num_strings, 23);
        assert_eq!(hdt.dict.objects.num_strings, 133);
        assert_eq!(v, hdt.triples_with_pattern(None, None, None).collect::<Vec<_>>(), "all triples not equal ???");
        assert_ne!(0, hdt.dict.string_to_id("http://www.snik.eu/ontology/meta", IdKind::Subject));
        for uri in ["http://www.snik.eu/ontology/meta/Top", "http://www.snik.eu/ontology/meta", "doesnotexist"] {
            let filtered: Vec<_> = v.clone().into_iter().filter(|triple| triple[0].as_ref() == uri).collect();
            let with_s: Vec<_> = hdt.triples_with_pattern(Some(uri), None, None).collect();
            assert_eq!(filtered, with_s, "results differ between triples_all() and S?? query for {}", uri);
        }
        let s = "http://www.snik.eu/ontology/meta/Top";
        let p = "http://www.w3.org/2000/01/rdf-schema#label";
        let o = "\"top class\"@en";
        let triple_vec = vec![[Arc::from(s), Arc::from(p), Arc::from(o)]];
        // triple patterns with 2-3 terms
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), Some(p), Some(o)).collect::<Vec<_>>(), "SPO");
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), Some(p), None).collect::<Vec<_>>(), "SP?");
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), None, Some(o)).collect::<Vec<_>>(), "S?O");
        assert_eq!(triple_vec, hdt.triples_with_pattern(None, Some(p), Some(o)).collect::<Vec<_>>(), "?PO");
        let et = "http://www.snik.eu/ontology/meta/EntityType";
        let meta = "http://www.snik.eu/ontology/meta";
        let subjects = ["ApplicationComponent", "Method", "RepresentationType", "SoftwareProduct"]
            .map(|s| meta.to_owned() + "/" + s)
            .to_vec();
        assert_eq!(
            subjects,
            hdt.subjects_with_po("http://www.w3.org/2000/01/rdf-schema#subClassOf", et).collect::<Vec<_>>()
        );
        assert_eq!(
            12,
            hdt.triples_with_pattern(None, Some("http://www.w3.org/2000/01/rdf-schema#subClassOf"), None).count()
        );
        assert_eq!(20, hdt.triples_with_pattern(None, None, Some(et)).count());
        let snikeu = "http://www.snik.eu";
        let triple_vec = [
            "http://purl.org/dc/terms/publisher", "http://purl.org/dc/terms/source",
            "http://xmlns.com/foaf/0.1/homepage",
        ]
        .into_iter()
        .map(|p| [Arc::from(meta), Arc::from(p), Arc::from(snikeu)])
        .collect::<Vec<_>>();
        assert_eq!(
            triple_vec,
            hdt.triples_with_pattern(Some(meta), None, Some(snikeu)).collect::<Vec<_>>(),
            "S?O multiple"
        );
        let s = "http://www.snik.eu/ontology/meta/хобби-N-0";
        assert_eq!(hdt.dict.string_to_id(s, IdKind::Subject), 49);
        assert_eq!(hdt.dict.id_to_string(49, IdKind::Subject)?, s);
        let o = "\"ХОББИ\"@ru";
        let triple_vec = vec![[Arc::from(s), Arc::from(p), Arc::from(o)]];
        assert_eq!(hdt.triples_with_pattern(Some(s), Some(p), None).collect::<Vec<_>>(), triple_vec);
        Ok(())
    }

    /// Test new_hybrid_cache creates a hybrid HDT with file-based components.
    /// Uses an isolated temp directory so it doesn't race with `cache` (which
    /// removes the shared cache file at `tests/resources/snikmeta.hdt.*`).
    #[cfg(feature = "cache")]
    #[test]
    fn hybrid_cache() -> Result<()> {
        use crate::triples::HybridCache;
        use std::path::PathBuf;
        use std::time::{SystemTime, UNIX_EPOCH};
        init();

        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let test_dir: PathBuf =
            std::env::temp_dir().join(format!("hdt-hybrid-cache-itest-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&test_dir)?;
        let path = test_dir.join("snikmeta.hdt");
        std::fs::copy("tests/resources/snikmeta.hdt", &path)?;
        let path_cache = HybridCache::get_cache_path(&path);

        // Create hybrid HDT (this will create or use existing cache)
        let hdt_hybrid = Hdt::new_hybrid_cache(&path)?;

        // Verify cache exists (either pre-existing or just created)
        assert!(path_cache.exists(), "Cache file should exist");

        // Basic checks - verify we can query the hybrid HDT
        let triples: Vec<StringTriple> = hdt_hybrid.triples_all().collect();
        assert_eq!(triples.len(), 328, "Should have 328 triples");

        // Check dictionary access works
        assert_eq!(hdt_hybrid.dict.shared.num_strings(), 43);
        assert_eq!(hdt_hybrid.dict.subjects.num_strings(), 6);
        assert_eq!(hdt_hybrid.dict.predicates.num_strings(), 23);
        assert_eq!(hdt_hybrid.dict.objects.num_strings(), 133);

        // Check triple pattern queries work
        let s = "http://www.snik.eu/ontology/meta/Top";
        let p = "http://www.w3.org/2000/01/rdf-schema#label";
        let o = "\"top class\"@en";
        let triple_vec = vec![[Arc::from(s), Arc::from(p), Arc::from(o)]];
        assert_eq!(
            triple_vec,
            hdt_hybrid.triples_with_pattern(Some(s), Some(p), Some(o)).collect::<Vec<_>>(),
            "SPO"
        );
        assert_eq!(triple_vec, hdt_hybrid.triples_with_pattern(Some(s), Some(p), None).collect::<Vec<_>>(), "SP?");

        // Load again from existing cache
        let hdt_hybrid2 = Hdt::new_hybrid_cache(&path)?;
        let triples2: Vec<StringTriple> = hdt_hybrid2.triples_all().collect();
        assert_eq!(triples, triples2, "Triples should match between fresh and cached load");

        // Compare with in-memory HDT
        let hdt_inmemory = snikmeta()?;
        let triples_inmemory: Vec<StringTriple> = hdt_inmemory.triples_all().collect();
        assert_eq!(triples, triples_inmemory, "Hybrid and in-memory HDT should have same triples");

        // Drop the hybrid mappings before removing the temp dir on Windows.
        drop(hdt_hybrid);
        drop(hdt_hybrid2);
        std::fs::remove_dir_all(&test_dir)?;

        Ok(())
    }

    /// Generic version of snikmeta_check that works with any HdtGeneric variant (Hdt, HdtHybrid, etc.)
    #[cfg(feature = "cache")]
    pub fn snikmeta_check_generic<D: DictSectPfcAccess, S: SequenceAccess, B: BitmapAccess>(
        hdt: &HdtGeneric<D, S, B>,
    ) -> Result<()> {
        let triples = &hdt.triples;
        assert_eq!(triples.bitmap_y.num_ones(), 49, "{:?}", triples.bitmap_y); // one for each subject
        let v: Vec<StringTriple> = hdt.triples_all().collect();
        assert_eq!(v.len(), 328);
        assert_eq!(hdt.dict.shared.num_strings(), 43);
        assert_eq!(hdt.dict.subjects.num_strings(), 6);
        assert_eq!(hdt.dict.predicates.num_strings(), 23);
        assert_eq!(hdt.dict.objects.num_strings(), 133);
        assert_eq!(v, hdt.triples_with_pattern(None, None, None).collect::<Vec<_>>(), "all triples not equal ???");
        assert_ne!(0, hdt.dict.string_to_id("http://www.snik.eu/ontology/meta", IdKind::Subject));
        for uri in ["http://www.snik.eu/ontology/meta/Top", "http://www.snik.eu/ontology/meta", "doesnotexist"] {
            let filtered: Vec<_> = v.clone().into_iter().filter(|triple| triple[0].as_ref() == uri).collect();
            let with_s: Vec<_> = hdt.triples_with_pattern(Some(uri), None, None).collect();
            assert_eq!(filtered, with_s, "results differ between triples_all() and S?? query for {}", uri);
        }
        let s = "http://www.snik.eu/ontology/meta/Top";
        let p = "http://www.w3.org/2000/01/rdf-schema#label";
        let o = "\"top class\"@en";
        let triple_vec = vec![[Arc::from(s), Arc::from(p), Arc::from(o)]];
        // triple patterns with 2-3 terms
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), Some(p), Some(o)).collect::<Vec<_>>(), "SPO");
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), Some(p), None).collect::<Vec<_>>(), "SP?");
        assert_eq!(triple_vec, hdt.triples_with_pattern(Some(s), None, Some(o)).collect::<Vec<_>>(), "S?O");
        assert_eq!(triple_vec, hdt.triples_with_pattern(None, Some(p), Some(o)).collect::<Vec<_>>(), "?PO");
        let et = "http://www.snik.eu/ontology/meta/EntityType";
        let meta = "http://www.snik.eu/ontology/meta";
        let subjects = ["ApplicationComponent", "Method", "RepresentationType", "SoftwareProduct"]
            .map(|s| meta.to_owned() + "/" + s)
            .to_vec();
        assert_eq!(
            subjects,
            hdt.subjects_with_po("http://www.w3.org/2000/01/rdf-schema#subClassOf", et).collect::<Vec<_>>()
        );
        assert_eq!(
            12,
            hdt.triples_with_pattern(None, Some("http://www.w3.org/2000/01/rdf-schema#subClassOf"), None).count()
        );
        assert_eq!(20, hdt.triples_with_pattern(None, None, Some(et)).count());
        let snikeu = "http://www.snik.eu";
        let triple_vec = [
            "http://purl.org/dc/terms/publisher", "http://purl.org/dc/terms/source",
            "http://xmlns.com/foaf/0.1/homepage",
        ]
        .into_iter()
        .map(|p| [Arc::from(meta), Arc::from(p), Arc::from(snikeu)])
        .collect::<Vec<_>>();
        assert_eq!(
            triple_vec,
            hdt.triples_with_pattern(Some(meta), None, Some(snikeu)).collect::<Vec<_>>(),
            "S?O multiple"
        );
        let s = "http://www.snik.eu/ontology/meta/хобби-N-0";
        assert_eq!(hdt.dict.string_to_id(s, IdKind::Subject), 49);
        assert_eq!(hdt.dict.id_to_string(49, IdKind::Subject)?, s);
        let o = "\"ХОББИ\"@ru";
        let triple_vec = vec![[Arc::from(s), Arc::from(p), Arc::from(o)]];
        assert_eq!(hdt.triples_with_pattern(Some(s), Some(p), None).collect::<Vec<_>>(), triple_vec);
        Ok(())
    }

    /// Benchmark test comparing load times and memory usage between in-memory and hybrid HDT.
    /// Run with: cargo test --features cache compare_load_times -- --nocapture
    #[cfg(feature = "cache")]
    #[test]
    #[ignore] // Run manually with --ignored flag
    fn compare_load_times() -> Result<()> {
        use crate::triples::CACHE_EXT;
        use std::path::Path;
        use std::time::Instant;
        init();

        let hdt_path = Path::new("tests/resources/snikmeta.hdt");

        println!("\n=== Comparing load times ===\n");

        // First, load the entire file into memory so we can use Cursor to track positions
        let file_contents = std::fs::read(hdt_path)?;

        // Test 1: Hdt::read() - fully in-memory
        println!("Loading with Hdt::read() (fully in-memory)...");
        let start = Instant::now();
        let cursor = std::io::Cursor::new(&file_contents);
        let hdt_in_memory = Hdt::read(cursor)?;
        let in_memory_time = start.elapsed();
        let in_memory_size = hdt_in_memory.size_in_bytes();

        println!("  Loaded in {in_memory_time:?}");
        println!("  Memory usage: {}", ByteSize(in_memory_size as u64));

        // Generate the HybridCache by tracking file positions
        let cache_name = format!("{}.{CACHE_EXT}", hdt_path.to_str().unwrap());
        println!("\nGenerating/loading HybridCache...");
        let cache_size = std::fs::metadata(&cache_name).map_or(0, |m| m.len());
        println!("  Cache size: {cache_size} bytes");

        // Test 2: Hdt::new_hybrid_cache() - hybrid/streaming
        println!("\nLoading with Hdt::new_hybrid_cache() (hybrid)...");
        let start = Instant::now();
        let hdt_hybrid = Hdt::new_hybrid_cache(hdt_path)?;
        let hybrid_time = start.elapsed();
        let hybrid_size = hdt_hybrid.size_in_bytes();

        println!("  Loaded in {hybrid_time:?}");
        println!("  Memory usage: {}", ByteSize(hybrid_size as u64));

        // Comparison
        println!("\n=== Results ===");
        println!("  In-memory load time:  {in_memory_time:?}");
        println!("  Hybrid load time:     {hybrid_time:?}");

        let speedup = in_memory_time.as_secs_f64() / hybrid_time.as_secs_f64();
        if hybrid_time < in_memory_time {
            println!("  Hybrid is {speedup:.2}x faster!");
        } else {
            println!("  In-memory is {:.2}x faster", 1.0 / speedup);
        }

        println!("\n  In-memory size:  {}", ByteSize(in_memory_size as u64));
        println!("  Hybrid size:     {}", ByteSize(hybrid_size as u64));

        let memory_saved = in_memory_size as i64 - hybrid_size as i64;
        if memory_saved > 0 {
            println!(
                "  Memory saved: {} ({:.1}%)",
                ByteSize(memory_saved as u64),
                (memory_saved as f64 / in_memory_size as f64) * 100.0
            );
        } else {
            println!("  Hybrid uses {} more memory", ByteSize((-memory_saved) as u64));
        }

        // Verify both work correctly by running the full check
        println!("\n=== Verifying correctness ===");

        let start = Instant::now();
        snikmeta_check_generic(&hdt_in_memory)?;
        let in_memory_check_time = start.elapsed();
        println!("  In-memory check time:  {in_memory_check_time:?}");

        let start = Instant::now();
        snikmeta_check_generic(&hdt_hybrid)?;
        let hybrid_check_time = start.elapsed();
        println!("  Hybrid check time:     {hybrid_check_time:?}");

        let query_speedup = in_memory_check_time.as_secs_f64() / hybrid_check_time.as_secs_f64();
        if hybrid_check_time < in_memory_check_time {
            println!("  Hybrid queries are {query_speedup:.2}x faster!");
        } else {
            println!("  In-memory queries are {:.2}x faster", 1.0 / query_speedup);
        }

        Ok(())
    }

    /// Helper test to generate HybridCache for snikmeta.hdt test file.
    /// Run with: cargo test --features cache generate_test_cache -- --nocapture
    #[cfg(feature = "cache")]
    #[test]
    #[ignore] // Run manually with --ignored flag
    fn generate_test_cache() -> Result<()> {
        use std::path::Path;
        init();

        let hdt_path = Path::new("tests/resources/snikmeta.hdt");
        let cache_name = HybridCache::get_cache_path(hdt_path);

        println!("Generating HybridCache for {hdt_path:?}...");

        // Generate cache
        let _ = HybridCache::write_cache_from_hdt_file(hdt_path)?;

        let cache_size = std::fs::metadata(&cache_name)?.len();
        println!("\n  Cache successfully written to {:?}", &cache_name);
        println!("  Cache file size: {}", ByteSize(cache_size));

        // Verify the cache can be loaded
        let _loaded_cache = HybridCache::read_from_file(&cache_name)?;
        println!("  Cache verified: can be loaded");

        // Verify a HDT can be created from cache
        let hdt_hybrid = Hdt::new_hybrid_cache(hdt_path)?;
        println!("  HdtHybrid created successfully");
        println!("  HdtHybrid memory size: {}", ByteSize(hdt_hybrid.size_in_bytes() as u64));

        Ok(())
    }
}
