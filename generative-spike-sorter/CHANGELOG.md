# Changelog

## [Unreleased]

### Added

- Run `gensort demo` on synthetic data or `gensort fit` on native NPZ recordings with supplied templates. The reference reports fitted events, diagnostics and provenance without requiring training data.
- Migrate legacy event indices to segment-local coordinates and validate event and unit examples against the published schemas.
- Export and validate Janus curation bundles, reconstruct voltage and import curation decisions without a Phy round trip.
- Check package contracts, scientific review gates and reference repeatability with the project task scripts.

### Validation

- The CPU sorter remains an engineering prototype. The 16 opened recordings are development data. Sealed v6 stays frozen pending independent recordings and the ADR-32 gates. Official KIASORT results are still required before v1.0.
