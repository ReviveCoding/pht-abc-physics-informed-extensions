# v11 Reproducibility Protocol

1. Preserve all v1-v10 frozen registries and negative results.
2. Use disjoint training, development, calibration, confirmation, and stress seed pools.
3. Run cumulative tests under pinned Python dependencies.
4. Generate `SOURCE_MANIFEST.sha256` after all current-source documentation is finalized.
5. Exclude generated results, caches, and local data from the source manifest.
6. Scan current source and documentation for secrets and local absolute paths.
7. Store real-data checksums and provenance separately from source.
8. Report unavailable datasets as gated, never as zero or omitted results.
9. Keep declared-shift diagnostic results separate from unknown-shift primary results.
10. Require private CI and clean-clone verification before merging the v11 branch.
