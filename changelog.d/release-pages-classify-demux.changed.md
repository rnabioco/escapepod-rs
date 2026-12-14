- **`classify`, `demux` and `convert` release mapped POD5 pages behind a
  forward pass.** Each now calls `Reader::release_signal_rows` once a read's
  (or an Arrow batch's) signal has been decoded or copied out, so resident
  memory (`RssFile`) tracks the working set instead of growing to the file's
  size. Advice only: calls and output are unchanged. Throughput is not yet
  measured.
