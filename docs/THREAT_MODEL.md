# Threat model

This document states what the system protects, who it defends against, and what is
explicitly out of scope. Every "defended" row is covered by an automated test in
`tests/` (file names in the last column).

## Assets and goals

| Goal | Meaning |
|---|---|
| **Attribution integrity** | A verified lineage really was registered by the identities it names. |
| **Lineage integrity** | Parent links, order and content of a verified lineage cannot be changed after the fact. |
| **Recoverability** | Provenance can be recovered from a copy whose metadata was stripped and whose pixels were transformed. |
| **No false provenance** | An unrelated image is not claimed to come from a registered asset. |
| **No laundering** | Someone else's registered image (or a copy of it) cannot be registered as new original work. |

## Parties and trust assumptions

| Party | Trusted for | Holds |
|---|---|---|
| **Registry authority** (CA) | Binding identity names to public keys (enrolment, revocation). In production it would verify the person or organisation first. | CA private key (encrypted). Its public key is the **trust anchor**, pinned by verifiers (like a root certificate store). |
| **Log operator** | Appending entries and signing tree heads. *Not* trusted to keep history honest: auditors check consistency. | Log private key (encrypted). Public key pinned by verifiers. |
| **Creators** (people, AI services) | Their own registrations only. | Their Ed25519 private key, encrypted with a passphrase. |
| **Verifiers** (anyone) | Nothing. Verification needs only public data and the two pinned anchors. | — |
| **Attacker** | — | See below. |

## Attacker capabilities and defences

| # | Attack | Defence | Status | Test |
|---|---|---|---|---|
| A1 | Strip metadata (screenshot, re-upload, format change) | Soft bindings: PDQ fingerprint (+8 dihedral variants), SSCD learned descriptor, ORB keypoint verification, TrustMark watermark | Defended within measured robustness (see `results/results.md`) | `test_retrieval.py`, `test_c2pa_api.py` |
| A2 | Edit a registry record (change creator, tool, parent) | `node_id = SHA-256(manifest)` + signature + transparency log inclusion | Defended | `test_tamper_creator_detected…`, `test_reattach…` |
| A3 | Replace a stored image | Hard binding: `content_sha256` in the signed manifest | Defended | `test_tamper_pixels_detected` |
| A4 | **Re-sign a forged record with the attacker's own key** | Key must be certified for the claimed creator by the pinned authority, valid at log time | Defended | `test_attack1_resign…` |
| A5 | Generate a fresh key and claim a victim's name | Not certified → refused at registration and at verification | Defended | `test_attack1b…`, `test_enrolment_binds_name_to_key` |
| A6 | Sign as someone by typing their name in the UI | Keys are passphrase-encrypted; loading requires the passphrase | Defended | `test_private_key_needs_passphrase` |
| A7 | Path traversal through an identity name | Names validated; key files named by a hash, never the raw name | Defended | `test_identity_names_cannot_escape_key_dir` |
| A8 | **Launder**: register a (modified) copy of someone's image as new original work | Registration policy: an image that matches registered content must declare a parent in that lineage | Defended for copies the matcher recognises (measured: see *laundering* in results) | `test_attack2_…` |
| A9 | Claim a fake parent (borrow credibility, or dodge A8) | Registration policy: declared parents must resemble the new image (PDQ / SSCD / keypoints, calibrated thresholds) | Defended (measured false-acceptance rate in results) | `test_fake_parent_claim_refused` |
| A10 | Rewrite or truncate history, back-date entries | RFC 9162 Merkle log; signed tree heads; inclusion proofs; consistency audit; parents must be logged before children | Defended against everyone except a log operator who also controls every copy of the old tree heads (see R2) | `test_tlog.py`, `test_backdated_parent_link_detected` |
| A11 | Forge a certificate by editing the trust store file | Certificates are signed by the pinned anchor | Defended | `test_forged_certificate_rejected` |
| A12 | Use a stolen / compromised key | Authority revokes it; signatures logged after the revocation time fail | Defended after revocation | `test_revocation_applies_from_its_time` |
| A13 | Copy a registered watermark onto an unrelated image (spoofing) | A watermark hit must be confirmed by a fingerprint check (Adobe "durable credentials" pattern) | Defended (measured spoof acceptance in results) | `eval_watermark` in `evaluate.py` |
| A14 | **Adversarial perturbation** to evade the fingerprint | Multiple independent soft bindings: a perturbation crafted against PDQ does not transfer to SSCD or the watermark | **Partially**: measured in results. A white-box attacker targeting all three at once was not evaluated. | `eval_adversarial` |
| A15 | Make two different images collide on PDQ (frame someone) | Matching only *recovers candidates*; a claim of provenance is reported with all evidence, and policy decisions use several descriptors | **Partially**: collision attacks on PDQ exist (Prokos et al. 2023); not evaluated | — |

## Residual risks (out of scope / future work)

| # | Risk | Why it remains | Mitigation path |
|---|---|---|---|
| R1 | **The authority enrols the wrong person** | Identity proofing is organisational, not cryptographic. | Use real certificate authorities / C2PA trust list; organisation validation. |
| R2 | **Malicious log operator shows different histories to different people** (split view) | One log, no external witnesses in this prototype. Tree heads are stored next to the log. | Publish signed tree heads to independent witnesses / gossip (as Certificate Transparency and Sigstore Rekor do). |
| R3 | **Registering stolen work first** ("first to register wins") | The registry cannot know who *really* made an image before it was registered. | Dispute process; register at creation time (in the generator / camera); trusted capture hardware. |
| R4 | **Heavy creative edits** of a registered image escape the laundering check | A strong img2img edit is, perceptually, a new image. The benchmark measures how often this happens. | Lower thresholds for a "related" review queue; model-side watermarks (Stable Signature, Tree-Ring) that survive regeneration better. |
| R5 | **Watermark removal by regeneration** (diffusion purification) | Known to remove most invisible watermarks (Zhao et al. 2023; WAVES benchmark, An et al. 2024). | Watermark is one of several bindings, never the only one. |
| R6 | **False matches grow with registry size** | A fixed pair-level false-match rate p gives roughly N·p false candidates per query for N assets. | Calibrate for the target scale (results report pair-level rates); require two independent descriptors to agree for automatic decisions. |
| R7 | **Privacy**: the registry links creators to images; queries reveal what users look at | A public registry is inherently linkable. | Private set membership / zero-knowledge proofs (see `docs/STANDARDS.md`), redaction, access control for manifest lookup (C2PA guidance). |
| R8 | Key storage on a laptop | Prototype stores encrypted PEM files. | HSM / OS keystore / passkeys. |

## Verification procedure (what "VERIFIED" means)

For the queried node and **every** ancestor (all parents of multi-parent nodes):

1. `SHA-256(canonical(manifest)) == node_id`
2. Ed25519 signature over the manifest is valid for `manifest.public_key`
3. That key is certified **for `manifest.creator`** by the pinned authority, and not revoked, at the log time
4. The node is in the transparency log: its inclusion proof verifies against the latest tree head, whose signature verifies with the pinned log key
5. Every parent was logged before the child
6. The stored pixels hash to `manifest.content_sha256`

The identification step (which registered asset does this image come from?) is
probabilistic and reported with its evidence (PDQ distance, SSCD similarity,
keypoint inliers, watermark id). The verification step is cryptographic.
