- **GPU demux completes on a 12 GB card at its default settings** (#557).
  Sizing the batch from VRAM was not enough on its own: on an RTX 3080 Ti a
  4.35M-read flow cell still ran out of memory a few minutes in, and each OOM
  halved the batch until the encoder was sending 16 reads per call. The batch was
  not what filled the card. onnxruntime's arenas never return memory, and the
  lattice decode allocated its buffers per batch from whatever they had left.
  Now (1) an OOM first makes the session release its unused arena memory and
  retries the same batch, and only a batch that still fails is halved; (2) the
  lattice decode reserves its buffers at start-up and reuses them; (3) the
  boundary CNN recovers the same way and recognises the same OOM wordings as the
  encoder. Batch sizes are unchanged.
