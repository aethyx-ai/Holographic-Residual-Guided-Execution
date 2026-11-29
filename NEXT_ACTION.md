# Next action

**Task:** run a small, licensed pretrained decoder-only transformer from a verified local checkpoint, then replace one attention and one MLP projection at a time with the packed reference in a paired forward test.

**Reason:** `tiny-lm-smoke-001` proved the packed mechanics on a locally trained character MLP but conventional INT4 beat the rank-2 rotated candidate on both checkpoint size and held-out NLL. A real pretrained tensor and real activations are needed before pursuing native kernels or claiming a quality gain.

**Prerequisite:** a local checkpoint or working access to an authorized source. This sandbox could not resolve GitHub, Hugging Face, or package registries. Record exact model/revision, license, parameter inventory, tokenizer, and hashes before use.

**Expected output and verification:** reproduce dense reference logits on fixed inputs first. For each replacement, report serialized bytes including scales/factors, projection output error on captured activations, and final held-out NLL/KL against dense and groupwise INT4. Record the exact commands, frozen proxy criteria and raw outputs; do not equate a one-layer replacement with an all-packed transformer.
