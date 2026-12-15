# M40 speaker data audit

The audit is read-only. It counts rows labeled `M40` in the Persian Speech Dataset and reports durations only when the dataset viewer exposes duration metadata. If duration metadata is absent, the report explicitly marks duration as unknown; it must not infer a low-data result from missing metadata.

No model weights, voice identity, or generated audio are modified by this audit.
