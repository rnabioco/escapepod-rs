- **`Reader::release_signal_rows` keeps a single pass over a large file from
  filling the resident set.** The reader maps the whole file and nothing
  behind the read position is ever dropped (`MADV_SEQUENTIAL` only widens
  readahead), so a front-to-back pass left the file's size in `RssFile`: 1.0
  to 2.5 GiB over a 1.7 GB file, past 8 GiB for one of about 5 GB. Calling it
  with a read's `signal_rows` after decoding applies `MADV_DONTNEED` to the
  pages holding them. Only this process's page tables are affected; the page
  cache and every borrowed byte stay valid, and a row read again just
  re-faults. Nothing calls it for you, so existing callers behave as before.
  Asserted by reading `RssFile` against an unreleased control.
