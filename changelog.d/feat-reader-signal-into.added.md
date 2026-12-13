- **`Reader::get_signal_into` decodes a read into a buffer the caller keeps.**
  Same samples as `get_signal`, but `out` is cleared and refilled instead of a
  fresh `Vec` being returned, and once `out` has the capacity the call makes no
  heap allocation at all (asserted with a counting allocator): rows are sliced
  from the mmap one at a time and SVB16 writes straight into the buffer, where
  `get_signal` allocated a chunk list, one `Vec` per chunk and the result.
  `SignalExtractor::get_signal_into`, `compression::decompress_signal_prefix_into`
  and `svb16::decode_split_into` are the same thing one layer down each.
- **`Dataset::batches(ids)` walks a dataset's reads in ascending file order.**
  Yields `DatasetBatch { file_index, batch_index, reader, batch, .. }` lazily;
  with `Some(&HashSet<Uuid>)` only batches holding a wanted read come back,
  with the matching rows. The filter never builds a read-id index: a file with
  a `.p5s` sidecar (or an already-resident index) is planned from it, any other
  is filtered batch by batch as it is walked, so there is no whole-column scan
  ahead of the first read as `reads_by_ids` and `owning_reader` pay.
- **`Reader` and `Dataset` are asserted `Send + Sync` at compile time**; it was
  true only by auto trait until now.
- **`decode_bench` example**: decode-only reads/s and samples/s for one POD5,
  first pass and warm passes, at a chosen thread count. First numbers are in
  `benchmarks/README.md`.
