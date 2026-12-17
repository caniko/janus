# Changelog

## [Unreleased]

### Added

- Run `gensort demo` on synthetic data or `gensort fit` on native NPZ recordings with supplied templates. The reference reports fitted events, diagnostics and provenance without requiring training data.
- Migrate legacy event indices to segment-local coordinates and validate event and unit examples against the published schemas.
- Use `gensort-bundle` to export and validate Janus curation bundles and replay decisions against the original fit. The Python API also reconstructs voltage.
- Check opened ADR-32 reports with `scripts/check_adr32.py`. Official KIASORT receipts now bind each score to its reference digest and check replay provenance.
- Check package contracts, scientific review gates and reference repeatability with the project task scripts.

### Fixed

- Accept fileless KIASORT output only after normal completion with two observed zero counts and an empty results directory. Preserve integer counts even for a million rows or more.
- Preserve original event indices in the experimental ownership split when rows are out of order. Distinguish silent contacts from attenuated local pulses.
- Use the block's calibrated samples for weak-event proposals instead of re-centering each short tile. Coverage is synthetic.
- Reunite compatible spikes from direct sibling trains and separate recurring alternative waveforms without dropping calls or changing their fitted voltage.

### Validation

- The CPU sorter remains an engineering prototype. The 16 opened recordings are development data. Sealed v6 stays frozen pending independent recordings and the ADR-32 gates. Official KIASORT results are still required before v1.0.
