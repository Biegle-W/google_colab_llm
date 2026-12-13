# Per-run results

One CSV per GPU session, same columns as `results/results.csv` plus `notes`. The queue scripts in
`tools/g4bench/` append each result here as soon as it is measured (copied off the runtime to Drive,
then committed), so a lost runtime never loses finished results. Rows are merged into `results/results.csv`
after review.

`2026-12-05-g4.csv` was rebuilt from the numbers posted in the project thread: the raw per-request
log was on the runtime's disk when Colab released the G4. Ranges are in `notes`; the main columns
hold the middle of the range.

[Tesla T4 smoke tests](t4/README.md) have their own folder. Numbered filenames distinguish multiple
sessions on the same date. The folder includes the available controller logs and tool validation metrics.
