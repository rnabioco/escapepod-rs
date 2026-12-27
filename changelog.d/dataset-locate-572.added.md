- **`Dataset::locate(ids)` says where each read is stored** (#572): its owning
  file, signal rows, calibration and `run_info_index`, sorted by
  `LocatedRead::storage_key` — `(file, first signal row)` — so fetching signal
  in the returned order is one forward sweep per file. Every file is asked in
  parallel and answers from its own read index, so unlike
  `reads_by_ids` + `owning_reader` it never builds the dataset-wide id map.
- **`SignalCalibration` carries `run_info_index`**, the read's position in the
  owning file's `run_infos()`.
