# Synthetic reader fixtures

This is the explicit Git exception for small, synthetic byte-level reader
fixtures. NCS partial records, Open Ephys metadata/data pairs, small NWB/HDF5
files and tiny Zarr trees may be committed here with their generation method,
expected interpretation and redistribution provenance.

Keep actual recordings in the ignored `data/` tree or an external mount. Gate A
uses a real local Neuralynx recording from `data/gate_a/ncs/` (or an explicitly
recorded external path); this fixture directory is not its storage location.

Prefer generators and the smallest fixtures that discriminate a reader bug.
An invalid fixture may deliberately contain malformed metadata. Generic package
JSON checks therefore exclude this directory; the reader's own negative tests
must consume it and assert the expected failure.

Interpreter caches remain ignored even under this fixture exception.

`partial.ncs` is original synthetic data from `lab.ncs(path, 7, 2.e-6, [1000000])`.
Only counts 0, 1, 2 are valid (0, 2, 4 µV); the 509 remaining words are sentinel
padding. `lab.nwb` writes synthetic regular and gapped ramps to a temporary file
with PyNWB and validates the file before use. Neither fixture uses lab data.
