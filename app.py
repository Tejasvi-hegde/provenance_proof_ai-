"""Streamlit demo:  streamlit run app.py"""
import copy
import io
import json
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from provenance import attacks, config, synth
from provenance.crypto import Identity, IdentityError, canonical
from provenance.fingerprint import hamming, pdq, sha256_bytes
from provenance.registry import (DuplicateError, LaunderingError, ParentMismatchError, PolicyError,
                                 Registry, make_action)
from seed_demo import DATA, DEMO_PASSPHRASES, KEYS, SAMPLES, open_registry, seed

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Provenance Proofs", layout="wide")


# --------------------------------------------------------------- shared state
@st.cache_resource
def get_registry() -> Registry:
    """ONE registry object shared by every browser session (thread-safe writes),
    so two tabs can no longer overwrite each other's registrations."""
    if not (DATA / "anchors.json").exists():
        seed()
    return open_registry()


@st.cache_resource
def c2pa_cache():
    return {}


reg = get_registry()


def short(n):
    return f"{n[:10]}…"


def label(n):
    m = reg.nodes[n]["manifest"]
    return f"{n[:10]}…  {m['creator']} / {reg.tool(n)}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Registry")
    c = st.columns(2)
    c[0].metric("Assets", len(reg.nodes))
    c[1].metric("Lineages", len(reg.roots()))
    ok_audit, audit_msg = reg.audit()
    (st.success if ok_audit else st.error)(f"Transparency log: {audit_msg}")
    st.caption(f"Trust anchor (authority): `{reg.anchors['authority'][:16]}…`  \n"
               f"Log key: `{reg.anchors['log'][:16]}…`")
    st.caption("Matching: PDQ (+dihedral)" + (" + SSCD" if reg.use_sscd else "")
               + " + ORB keypoints" + (" + TrustMark watermark" if reg.use_watermark else ""))
    st.caption(f"Thresholds: PDQ ≤ {config.PDQ_MATCH}, SSCD ≥ {config.SSCD_MATCH:.2f}")
    if not reg.can_write:
        st.warning("Read-only: operator keys not found. Click *Reset demo data* to create them.")
    if st.button("Reset demo data", help="Rebuild the registry, keys and sample images (~1 min)"):
        with st.spinner("Rebuilding…"):
            seed()
        get_registry.clear()
        c2pa_cache().clear()
        st.rerun()

st.title("Provenance Proofs for AI-Generated Derivative Content")
st.caption("Certified identities · signed manifests · transparency log · perceptual fingerprints "
           "(PDQ, SSCD) · invisible watermark · C2PA Content Credentials")


# ------------------------------------------------------------------ helpers
def show_chain(node_id: str, title: str, r_: Registry | None = None):
    r_ = r_ or reg
    ok, rep = r_.verify_chain(node_id)
    (st.success if ok else st.error)(
        f"{title}: lineage {'VERIFIED' if ok else 'BROKEN / TAMPERED'} "
        f"({len(rep)} node(s), {max(x['depth'] for x in rep) + 1} generation(s))")
    by_depth = {}
    for x in rep:
        by_depth.setdefault(x["depth"], []).append(x)
    names = {0: "Selected", 1: "Parent", 2: "Grandparent"}
    for d in sorted(by_depth):
        st.markdown(f"**{names.get(d, f'Ancestor (generation -{d})')}**")
        cols = st.columns(max(4, len(by_depth[d])))
        for col, x in zip(cols, by_depth[d]):
            with col:
                if (r_.assets / f"{x['node']}.png").exists():
                    st.image(r_.image(x["node"]), width="stretch")
                st.write(f"{'✅' if x['ok'] else '❌'} {x['why']}")
                m = r_.nodes.get(x["node"], {}).get("manifest", {})
                a = (m.get("actions") or [{}])[0]
                st.caption(f"`{short(x['node'])}`  \ncreator: **{m.get('creator')}**  \n"
                           f"tool: {a.get('softwareAgent')}  \nnote: {m.get('note')}")
                with st.expander("checks"):
                    for k, (okk, why) in x["checks"].items():
                        st.write(f"{'✅' if okk else '❌'} **{k}**: {why}")


def pick_image(key: str):
    up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], key=f"up_{key}")
    samples = sorted(SAMPLES.glob("*")) if SAMPLES.exists() else []
    pick = st.selectbox("…or use a sample image", ["-"] + [p.name for p in samples], key=f"sm_{key}")
    if up:
        data = up.getvalue()
        return Image.open(io.BytesIO(data)).convert("RGB"), up.name, data
    if pick != "-":
        data = (SAMPLES / pick).read_bytes()
        return Image.open(io.BytesIO(data)).convert("RGB"), pick, data
    return None, "", b""


STATUS_TEXT = {
    "exact": (st.success, "EXACT MATCH: byte-identical to a registered asset."),
    "watermark": (st.success, "WATERMARK FOUND: the invisible watermark identifies the registered asset "
                              "(confirmed by its fingerprint)."),
    "derived": (st.warning, "MODIFIED COPY: matches a registered asset."),
    "related": (st.info, "POSSIBLY DERIVED (weak evidence): resembles a registered asset, like a heavy "
                         "edit would. Not a confident match."),
    "unknown": (st.error, "NO PROVENANCE FOUND: no registered asset matches."),
}


def verdict(img):
    res = reg.identify(img)
    fn, txt = STATUS_TEXT[res["status"]]
    fn(txt)
    if res["ambiguous"]:
        st.info("Several generations of the same lineage match almost equally well (e.g. the image "
                "sits between a parent and its child); the best match is shown.")
    wm = res.get("watermark")
    if wm:
        st.caption(f"Watermark id {wm['id']} → {short(wm['node']) if wm.get('node') else 'unregistered'}"
                   f"{' (confirmed)' if wm.get('confirmed') else ''}{' - ' + wm['note'] if wm.get('note') else ''}")
    if res["candidates"]:
        rows = [{"asset": label(c["node"]), "PDQ distance (of 256)": c["pdq"],
                 "SSCD similarity": None if c["sscd"] is None else round(c["sscd"], 3),
                 "keypoint inliers": c["inliers"], "matched via": ", ".join(c["via"]) or "-"}
                for c in res["candidates"]]
        st.dataframe(rows, hide_index=True)
    return res


def exif_of(img) -> dict:
    try:
        ex = img.getexif()
        tags = {0x013B: "Artist", 0x0131: "Software", 0x010E: "ImageDescription",
                0x0132: "DateTime", 0x010F: "Make", 0x0110: "Model"}
        return {tags[k]: str(v) for k, v in ex.items() if k in tags}
    except Exception:
        return {}


def c2pa_of(data: bytes):
    try:
        from provenance.c2pa_export import read_c2pa
    except ImportError:
        return None
    for fmt in ("image/jpeg", "image/png"):
        s = read_c2pa(data, fmt)
        if s:
            return s
    return None


tabs = st.tabs(["1. Verify an image", "2. Attack lab", "3. Metadata vs C2PA vs ours",
                "4. Browse lineages", "5. Register", "6. Tamper test", "7. Transparency log",
                "8. C2PA export", "9. Benchmark"])

# ------------------------------------------------------------------ verify
with tabs[0]:
    st.write("Upload any image (even a screenshot with all metadata stripped). The system "
             "recovers its registered source and proves the whole lineage.")
    img, name, raw = pick_image("verify")
    if img is not None:
        c1, c2 = st.columns([1, 3])
        c1.image(img, caption=f"Query: {name}", width="stretch")
        with c2:
            res = verdict(img)
            st.caption(f"PDQ: `{pdq(img)[0]}` (quality {res['quality']})")
        if res["node"]:
            st.markdown("##### Query vs the registered asset it matched")
            a, b = st.columns(2)
            a.image(img, caption="Query", width="stretch")
            b.image(reg.image(res["node"]), caption=f"Registered: {label(res['node'])}", width="stretch")
            show_chain(res["node"], "Matched asset")

# ------------------------------------------------------------------ attack lab
with tabs[1]:
    st.write("Pick a registered image, apply a transformation, and see whether provenance is "
             "still recovered.")
    node = st.selectbox("Registered asset", list(reg.nodes), key="al_node", format_func=label)
    src = reg.image(node)
    att = st.selectbox("Transformation", list(attacks.ATTACKS), index=1)
    out = attacks.ATTACKS[att](src)
    c1, c2 = st.columns(2)
    c1.image(src, caption="Registered", width="stretch")
    c2.image(out, caption=f"After: {att}", width="stretch")
    f = reg.features(out)
    s = reg.similarity(f, node)
    m = st.columns(3)
    m[0].metric("PDQ distance (dihedral)", f"{s['pdq']} / 256", delta=f"match ≤ {config.PDQ_MATCH}",
                delta_color="off")
    if s["sscd"] is not None:
        m[1].metric("SSCD similarity", f"{s['sscd']:.3f}", delta=f"match ≥ {config.SSCD_MATCH:.2f}",
                    delta_color="off")
    r = reg.identify(out)
    hit = r["node"] == node or (r["node"] and node in reg.family(r["node"]))
    m[2].metric("System verdict", r["status"])
    (st.success if hit and r["status"] != "related" else st.error)(
        "Provenance recovered." if r["node"] == node else
        ("Recovered a relative in the same lineage." if hit else "Provenance lost."))
    if st.button("Run ALL transformations on this asset"):
        rows = []
        for a, fn in attacks.ATTACKS.items():
            q = fn(src)
            rr = reg.identify(q)
            ss = reg.similarity(reg.features(q), node)
            rows.append({"Transformation": a, "PDQ dist": ss["pdq"],
                         "SSCD": None if ss["sscd"] is None else round(ss["sscd"], 3),
                         "Verdict": rr["status"], "Correct asset": "yes" if rr["node"] == node else "NO"})
        st.dataframe(rows, hide_index=True)

# ------------------------------------------------------------------ metadata vs ours
with tabs[2]:
    st.write("EXIF and C2PA Content Credentials live inside the file and disappear when an image is "
             "screenshotted, converted or re-uploaded. Compare all three on the same file.")
    img, name, raw = pick_image("meta")
    st.caption("Try `12_with_c2pa_credentials.jpg` and `08_with_metadata.jpg`, then `02_screenshot.jpg`.")
    if img is not None:
        L, M, R = st.columns(3)
        with L:
            st.markdown("#### EXIF metadata")
            meta = exif_of(Image.open(io.BytesIO(raw)))
            if meta:
                st.success("Metadata found (but anyone can edit it: it is not signed)")
                st.json(meta)
            else:
                st.error("No metadata.")
        with M:
            st.markdown("#### C2PA Content Credentials")
            store = c2pa_of(raw)
            if store:
                from provenance.c2pa_export import lineage_from_c2pa
                st.success(f"Signed manifest found: {store.get('_validation_state', '')}")
                for x in lineage_from_c2pa(store):
                    st.write(f"- {x['title']} · {', '.join(x['actions'])}")
                codes = [v.get("code") for v in store.get("validation_status", [])]
                if codes:
                    st.caption("Validator notes: " + ", ".join(codes)
                               + " (our test CA is not on the public trust list)")
            else:
                st.error("No Content Credentials.")
        with R:
            st.markdown("#### Our approach (soft bindings)")
            res = reg.identify(img)
            fn, txt = STATUS_TEXT[res["status"]]
            fn(txt)
            if res["node"]:
                ok, _ = reg.verify_chain(res["node"])
                st.write(f"Creator: **{reg.creator(res['node'])}**, tool: **{reg.tool(res['node'])}**, "
                         f"lineage {'verified ✅' if ok else 'BROKEN ❌'}")

# ------------------------------------------------------------------ browse
with tabs[3]:
    roots = reg.roots()
    sel = st.selectbox("Root asset", roots, key="br",
                       format_func=lambda r: f"{r[:12]}…  ({reg.nodes[r]['manifest']['note']})")
    if sel:
        gen, cur, seen = 0, [sel], set()
        while cur:
            st.markdown(f"**Generation {gen}**")
            cols = st.columns(max(len(cur), 4))
            for col, nid in zip(cols, cur):
                m = reg.nodes[nid]["manifest"]
                extra = f" · {len(m['parents'])} parents" if len(m["parents"]) > 1 else ""
                col.image(reg.image(nid), width=200, caption=f"{m['creator']} · {reg.tool(nid)}{extra}")
                with col.expander("manifest"):
                    st.json(m)
            seen |= set(cur)
            cur = list(dict.fromkeys(c for n in cur for c in reg.children(n) if c not in seen))
            gen += 1

# ------------------------------------------------------------------ register
with tabs[4]:
    st.write("Register new work. The registry checks who you are (certified key + passphrase), refuses "
             "to register someone else's image as original work, and checks that declared parents "
             "really resemble the new image.")
    if not reg.can_write:
        st.warning("Registry is read-only (operator keys missing). Use *Reset demo data*.")
    names = reg.trust.names()
    with st.expander("Enrol a new identity"):
        nn = st.text_input("Name", "Charlie (demo)", key="en_name")
        npw = st.text_input("Passphrase", type="password", key="en_pw")
        if st.button("Create key & enrol", disabled=not reg.can_write):
            try:
                ident = Identity.create(nn, KEYS, npw)
                reg.enroll(ident.name, ident.public_hex)
                st.success(f"Enrolled {ident.name} (key id {ident.key_id}). In a real deployment the "
                           "authority would verify the person first.")
            except Exception as e:
                st.error(str(e))
    who = st.selectbox("Sign as", names, key="who")
    pw = st.text_input("Passphrase", type="password", key="pw",
                       help="Demo passphrases: " + ", ".join(f"{k}: {v}" for k, v in DEMO_PASSPHRASES.items()))
    new, name, _ = pick_image("reg")
    if new is not None:
        new = new.copy()
        new.thumbnail((512, 512))
        st.image(new, width=260)
        f = reg.features(new)
        cands = [c for c in reg.candidates(f) if c["match"]]
        if cands:
            st.info("This image resembles: " + "; ".join(label(c["node"]) for c in cands[:3]))
        parents = st.multiselect("Parents (empty = original work)", list(reg.nodes),
                                 default=[cands[0]["node"]] if cands else [], format_func=label, key="pn")
        c1, c2 = st.columns(2)
        tool = c1.text_input("Tool", "img2img")
        model = c2.text_input("Model", "stabilityai/sd-turbo")
        prompt = c1.text_input("Prompt / edit instruction", "")
        strength = c2.slider("Edit strength", 0.0, 1.0, 0.5)
        note = st.text_input("Note", "registered via demo UI")
        add_wm = st.checkbox("Embed invisible watermark (TrustMark)", value=reg.use_watermark,
                             disabled=not reg.use_watermark)
        if st.button("Sign & register", disabled=not reg.can_write):
            try:
                ident = Identity.load(who, KEYS, pw)
            except IdentityError as e:
                st.error(f"Cannot sign as {who}: {e}")
            else:
                try:
                    with st.spinner("Checking policy, signing, logging…"):
                        nid = reg.register(new, ident, parents=parents, note=note, add_watermark=add_wm,
                                           action=make_action(tool, parents, model=model, prompt=prompt,
                                                              strength=strength if parents else None))
                    st.success(f"Registered node {nid[:16]}… (log entry #{reg.log.entry(nid)['index']})")
                    buf = io.BytesIO()
                    reg.image(nid).save(buf, "PNG")
                    st.download_button("Download the registered (watermarked) image", buf.getvalue(),
                                       f"{nid[:12]}.png", "image/png")
                    show_chain(nid, "New node")
                except LaunderingError as e:
                    st.error(f"Refused (laundering): {e}")
                except ParentMismatchError as e:
                    st.error(f"Refused (parent claim): {e}")
                except DuplicateError as e:
                    st.error(f"Refused (duplicate): {e}")
                except PolicyError as e:
                    st.error(f"Refused: {e}")

# ------------------------------------------------------------------ tamper
with tabs[5]:
    st.write("Simulate attackers. Each attack runs on a throw-away **copy** of the registry, so the "
             "real one is never touched (and nothing is lost if the app crashes mid-attack).")
    leaf_opts = [n for n in reg.leaves() if reg.parents(n)]
    leaf = st.selectbox("Target asset", leaf_opts, key="t", format_func=label)
    modes = {
        "forge": "Edit the parent's record to claim someone else made it",
        "pixels": "Replace the parent's stored image with a different picture",
        "reattach": "Re-attach the asset to a different parent (rewrite history)",
        "resign": "Re-sign the parent with the attacker's own key (signature is valid, but the key is not certified for that creator)",
        "launder": "Register a screenshot of the asset as the attacker's own original work",
        "history": "Rewrite the transparency log (drop an entry and rebuild)",
    }
    mode = st.radio("Attack", list(modes), format_func=modes.get, key="tm")
    if st.button("Launch attack"):
        tmp = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(DATA, tmp / "data", ignore=shutil.ignore_patterns("keys"))
            r2 = Registry(tmp / "data", use_watermark=False)
            mallory = Identity.ephemeral("Mallory")
            victim = r2.parents(leaf)[0]
            if mode == "forge":
                r2.nodes[victim]["manifest"]["creator"] = "Mallory"
                show_chain(leaf, "After attack", r2)
            elif mode == "pixels":
                synth.base_image(777).resize((512, 512)).save(r2.assets / f"{victim}.png")
                show_chain(leaf, "After attack", r2)
            elif mode == "reattach":
                other = [x for x in r2.roots() if x not in r2.lineage_roots(leaf)]
                r2.nodes[leaf]["manifest"]["parents"] = [other[0] if other else victim]
                show_chain(leaf, "After attack", r2)
            elif mode == "resign":
                m = copy.deepcopy(r2.nodes[victim]["manifest"])
                m["public_key"] = mallory.public_hex
                payload = canonical(m)
                nid = sha256_bytes(payload)
                shutil.copy(r2.assets / f"{victim}.png", r2.assets / f"{nid}.png")
                r2.nodes[nid] = {"manifest": m, "signature": mallory.sign(payload)}
                st.caption(f"Forged record {short(nid)} still says creator = {m['creator']}, "
                           "and its signature is mathematically valid:")
                show_chain(nid, "Forged record", r2)
            elif mode == "launder":
                ca, lo = Identity.ephemeral("CA"), Identity.ephemeral("Log")
                # give the copy throw-away operators so the attempt can be made at all
                r2.anchors.update({"authority": ca.public_hex, "log": lo.public_hex})
                r2.trust.anchor = ca.public_hex
                r2.log.log_key = lo.public_hex
                r2.attach_operators(ca, lo)
                r2.enroll("Mallory", mallory.public_hex)
                try:
                    r2.register(attacks.screenshot(r2.image(leaf)), mallory, "text-to-image")
                    st.error("Laundered copy was ACCEPTED")
                except PolicyError as e:
                    st.success(f"Refused: {e}")
            elif mode == "history":
                lg = r2.log
                del lg.entries[1]
                for i, e in enumerate(lg.entries):
                    e["index"] = i
                lg.save()
                r3 = Registry(tmp / "data", use_watermark=False)
                ok, why = r3.audit()
                (st.success if ok else st.error)(f"Audit: {why}")
                show_chain(leaf, "After attack", r3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        st.caption("The real registry was never modified.")
    ok, _ = reg.verify_chain(leaf)
    st.caption(f"Real registry, this lineage: {'verified ✅' if ok else 'broken ❌'}")

# ------------------------------------------------------------------ log
with tabs[6]:
    st.write("Every registration is appended to a Merkle-tree log (RFC 9162, as in Certificate "
             "Transparency). The operator signs each tree head; inclusion proofs show an entry is in "
             "the log, consistency proofs show the log was only ever appended to.")
    sth = reg.log.head()
    if sth:
        st.json(sth)
        rows = [{"#": e["index"], "node": short(e["node_id"]), "creator": reg.creator(e["node_id"]),
                 "log time": e["log_time"]} for e in reg.log.entries]
        st.dataframe(rows, hide_index=True)
        n = st.selectbox("Inclusion proof for", list(reg.nodes), format_func=label, key="lp")
        p = reg.log.prove(n)
        ok, why, _ = reg.log.check(n)
        (st.success if ok else st.error)(f"{why} — proof of {len(p['proof'])} hashes verifies against "
                                         f"the signed root `{sth['body']['root_hash'][:16]}…`")
        with st.expander("proof"):
            st.json(p)
        size = sth["body"]["tree_size"]
        if size > 1:
            old = st.slider("Consistency proof from an older tree size", 1, size - 1, max(1, size // 2))
            from provenance.tlog import verify_consistency
            cp = reg.log.tree.consistency_proof(old, size)
            good = verify_consistency(old, size, reg.log.tree.root(old), reg.log.tree.root(size), cp)
            (st.success if good else st.error)(
                f"Tree of size {old} is a prefix of the current tree ({len(cp)}-hash proof).")

# ------------------------------------------------------------------ C2PA export
with tabs[7]:
    st.write("Export an asset as a JPEG with real, signed **C2PA Content Credentials** (official "
             "c2pa-python SDK). Every ancestor is embedded as a `parentOf` ingredient carrying its own "
             "signed manifest, so the whole lineage travels inside the file — until a screenshot "
             "strips it, which is when our soft bindings take over.")
    n = st.selectbox("Asset", list(reg.nodes), format_func=label, key="cx")
    if st.button("Export with Content Credentials"):
        try:
            from provenance.c2pa_export import export_c2pa, lineage_from_c2pa, read_c2pa
            with st.spinner("Signing…"):
                data = export_c2pa(reg, n, DATA / "certs", _cache=c2pa_cache())
            store = read_c2pa(data)
            st.success(f"Signed. Validation state: {store.get('_validation_state')} "
                       f"(notes: {', '.join(v.get('code') for v in store.get('validation_status', [])) or 'none'})")
            for x in lineage_from_c2pa(store):
                st.write(f"- **{x['creator']}** · `{(x['node_id'] or '')[:12]}` · {', '.join(x['actions'])}")
            st.download_button("Download signed JPEG", data, f"{n[:12]}_c2pa.jpg", "image/jpeg")
            with st.expander("Manifest store (JSON)"):
                st.json({k: v for k, v in store.items() if k != "_validation_state"})
        except ImportError:
            st.error("pip install c2pa-python")

# ------------------------------------------------------------------ benchmark
with tabs[8]:
    md = RESULTS / "results.md"
    if md.exists():
        st.markdown("Full methodology: `docs/EVALUATION.md`. Re-run with `python evaluate.py` "
                    "(about an hour on CPU) or `python evaluate.py --quick`.")
        for p in ["robustness_real.png", "attacks_real.png", "roc_real.png", "robustness_synthetic.png",
                  "scalability.png"]:
            if (RESULTS / p).exists():
                st.image(str(RESULTS / p), width="stretch")
        with st.expander("results.md", expanded=True):
            st.markdown(md.read_text(encoding="utf-8"))
    else:
        st.info("No results yet. Run `python evaluate.py`.")
