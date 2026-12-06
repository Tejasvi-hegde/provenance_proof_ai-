# Standards alignment, related work and positioning

## 1. Where this project sits: C2PA "soft bindings" + manifest repository

The Coalition for Content Provenance and Authenticity (C2PA) standard attaches a
signed **manifest** to a file and links it to the pixels by a cryptographic **hard
binding** (a hash). The manifest lives in the file's metadata, so a screenshot or
re-upload removes it. C2PA 2.x addresses this with **soft bindings**: invisible
watermarks and perceptual fingerprints computed from the pixels, used to look the
manifest up again in a **manifest repository** through the *Soft Binding Resolution
API*. Adobe ships this as "Durable Content Credentials": a TrustMark watermark plus
a fingerprint plus the signed manifest.

**This project is a working, open, measured prototype of that architecture**, with
three additions the standard does not define: lineage-aware matching across
generations, a registration policy against laundering, and a transparency log.

| C2PA concept | This project |
|---|---|
| Manifest + claim signature | Signed manifest (Ed25519) per node; exported as a real C2PA manifest signed with an X.509 chain (`provenance/c2pa_export.py`, official `c2pa-python` SDK) |
| Hard binding | `content_sha256` of the stored asset |
| Soft binding (fingerprint) | PDQ 256-bit hash (+ dihedral), SSCD 512-d descriptor |
| Soft binding (watermark) | Adobe TrustMark, variant Q, 40-bit id with BCH_SUPER error correction (C2PA alg `com.adobe.trustmark.Q`) |
| Ingredients (`parentOf`) | Manifest `parents` list (several allowed); exported as nested C2PA ingredients, each carrying its own manifest |
| Actions (`c2pa.created`, `c2pa.opened`, `c2pa.edited`) + `digitalSourceType` | Manifest `actions` with tool, model, model hash, prompt, seed, strength; IPTC `trainedAlgorithmicMedia` / `compositeWithTrainedAlgorithmicMedia` |
| Manifest repository + Soft Binding Resolution API | `api.py`: `GET /matches/byBinding`, `POST /matches/byContent`, `GET /manifests/{id}` (`application/c2pa`), `GET /services/supportedAlgorithms` |
| Trust list / X.509 certificates | Registry authority issuing identity certificates (`provenance/trust.py`); a test X.509 CA for C2PA export |
| (not in C2PA) | RFC 9162 transparency log, laundering policy, parent-plausibility check, multi-generation disambiguation |

### Honest gaps

- **Algorithm identifiers.** C2PA requires soft-binding algorithms to be on its
  registered list. TrustMark is (`com.adobe.trustmark.Q`). PDQ appears only as a
  *specific company's deployment* (`com.originalpictures.pdq.1`), and SSCD is not listed. Using
  someone else's identifier would misrepresent us, so the project uses its own
  namespaced ids (`org.provenance-proof.pdq.1`, `org.provenance-proof.sscd.1`) and
  stores them in a custom assertion (`org.provenance-proof.soft-bindings`) rather than
  the standard `c2pa.soft-binding` assertion. A production deployment would register
  its algorithms with C2PA.
- **Trust.** Exported manifests validate cryptographically, but validators report
  `signingCredential.untrusted` because the test CA is not on the C2PA trust list.
- **API.** Endpoint paths, parameters and response shapes follow the C2PA Soft
  Binding API; authentication, rate limiting and `byReference` are not implemented.

## 2. Related work

### Provenance standards and deployed systems
- **C2PA** technical specification 2.x and Soft Binding API; implementation guidance on manifest repositories and privacy.
- **Adobe Content Credentials / Durable Content Credentials**: TrustMark watermark + fingerprint + manifest cloud.
- **Google SynthID**: watermark for Google's generators (closed).
- **ISCC** (ISO 24138): open, multi-modal content code, the only open fingerprint on the C2PA soft-binding list.

### Perceptual fingerprints and copy detection
- **PDQ** (Meta, ThreatExchange): 256-bit DCT hash with quality score and dihedral variants. Used here via the reference implementation.
- **SSCD**, Pizzi et al., *A Self-Supervised Descriptor for Image Copy Detection*, CVPR 2022: contrastive learning with entropy regularisation; state of the art on DISC21 at publication.
- **DISC21 / Image Similarity Challenge 2021** (Douze et al., 2022): benchmark of 1M reference images with AugLy-transformed queries. Winning entries used strong augmentation, self-supervised descriptors and local verification of global candidates. This project follows that recipe at small scale: global retrieval, then keypoint verification.

### Attacks on perceptual hashing
- Jain, Creţu, de Montjoye, *Adversarial Detection Avoidance Attacks*, USENIX Security 2022: more than 99.9% evasion of pHash, dHash, aHash and PDQ with near-invisible changes. `provenance/adversarial.py` implements a simplified white-box variant and the benchmark measures it.
- Prokos et al., *Squint Hard Enough*, USENIX Security 2023: evasion and collision attacks on PhotoDNA and PDQ.
- Struppek et al., *Learning to Break Deep Perceptual Hashing* (FAccT 2022): attacks on NeuralHash.

### Invisible watermarking
- **TrustMark** (Bui et al., Adobe, 2023): universal post-hoc watermark, open source, C2PA-listed. Used here.
- **Stable Signature** (Fernandez et al., ICCV 2023) and **Tree-Ring** (Wen et al., NeurIPS 2023): watermarks built into the generator, more robust to regeneration.
- **WAVES** (An et al., ICML 2024): watermark robustness benchmark. It reports that diffusion-based and adversarial attacks remove most watermarks, which is why a watermark is never the only binding here.
- Zhao et al., *Invisible Image Watermarks Are Provably Removable Using Generative AI* (2023).

### Verifiable editing and zero-knowledge proofs (future work)
- **PhotoProof** (Naveh & Tromer, IEEE S&P 2016): zk-SNARK proofs that a signed photo was edited only by permitted operations.
- **VerITAS** (Datta, Chen, Boneh, 2024): the same idea for images of around 30 MP. A 90 MB image proof takes about 13 minutes on AWS.
- **HyperVerITAS** (Greiner, Mowery, Soni, PETS 2026): 33 MP proofs on commodity hardware.
- **ZK-JPEG** (2026): handles lossy JPEG compression, which earlier schemes did not survive.

A natural extension of this project is to attach such a proof to a registered edit
("this child is the parent with crop + colour adjustment and nothing else"), turning
a *claimed* `c2pa.edited` action into a *proven* one. Generative edits such as
img2img are far beyond current proof systems: proving a diffusion model's inference
is zkML territory and orders of magnitude more expensive.

### Transparency logs
- **Certificate Transparency**, RFC 6962 / RFC 9162: Merkle tree, signed tree heads, inclusion and consistency proofs. Implemented in `provenance/tlog.py`, with proofs tested exhaustively against brute force.
- **Sigstore Rekor**: transparency log for software signatures; the model for witnessing (future work, threat R2).

## 3. What is new here (contribution statement)

1. **Lineage-aware recovery.** Existing soft-binding systems map a copy back to *one* manifest. Here the matched node anchors a verified multi-generation DAG, the system reports when the generation is ambiguous, and it recovers the parent of an unregistered new edit.
2. **Anti-laundering registration policy.** A registry that refuses to certify a copy of registered content as new work, and checks parent claims, with measured error rates.
3. **Defence in depth with measured trade-offs.** Hash, learned descriptor, keypoints and watermark, each evaluated alone and combined, under 41 transformations and an adversarial attack, on real Stable Diffusion edits, with thresholds calibrated on a held-out split.
4. **Tamper-evident registry.** Identity certificates, transparency log and chain verification, with every attack from the threat model tested.
