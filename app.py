"""Streamlit demo:  streamlit run app.py"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

from provenance import attacks
from provenance.crypto import Identity
from provenance.fingerprint import hamming, phash
from provenance.registry import MATCH_THRESHOLD, Registry
from seed_demo import seed

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SAMPLES = ROOT / "samples"
RESULTS = ROOT / "results"

st.set_page_config(page_title="Provenance Proofs", layout="wide")

if not (DATA / "registry.json").exists():
    seed()


def load_reg() -> Registry:
    return Registry(DATA)


if "reg" not in st.session_state:
    st.session_state.reg = load_reg()
reg: Registry = st.session_state.reg

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Registry")
    st.metric("Registered assets", len(reg.nodes))
    st.metric("Lineages (roots)", len(reg.roots()))
    st.caption(f"Match threshold: {MATCH_THRESHOLD} / 256 bits")
    if st.button("Reset demo data", help="Rebuild the registry and sample images"):
        seed()
        st.session_state.reg = load_reg()
        st.rerun()

st.title("Provenance Proofs for AI-Generated Derivative Content")
st.caption("Signed manifests + perceptual fingerprints + hash-linked lineage DAG")


# ------------------------------------------------------------------ helpers
def show_chain(node_id: str, title: str, reg_=None):
    r_ = reg_ or reg
    ok, rep = r_.verify_chain(node_id)
    (st.success if ok else st.error)(
        f"{title}: lineage {'VERIFIED' if ok else 'BROKEN / TAMPERED'} "
        f"({len(rep)} generation(s))")
    labels = ["Selected node", "Parent", "Grandparent", "Great-grandparent"]
    cols = st.columns(len(rep))
    for col, r, lab in zip(cols, rep, labels):
        with col:
            st.markdown(f"**{lab}**")
            if (r_.assets / f"{r['node']}.png").exists():
                st.image(r_.image(r["node"]), use_container_width=True)
            m = r_.nodes.get(r["node"], {}).get("manifest", {})
            st.write(f"{'✅' if r['ok'] else '❌'} {r['why']}")
            st.caption(f"id `{r['node'][:12]}…`  \ncreator: {m.get('creator')}  \n"
                       f"tool: {m.get('tool')}  \nnote: {m.get('note')}")


def pick_image(key: str):
    """Upload or choose a sample. Returns (PIL image | None, name)."""
    up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], key=f"up_{key}")
    samples = sorted(SAMPLES.glob("*")) if SAMPLES.exists() else []
    pick = st.selectbox("…or use a sample image", ["-"] + [p.name for p in samples], key=f"sm_{key}")
    if up:
        return Image.open(up).convert("RGB"), up.name
    if pick != "-":
        return Image.open(SAMPLES / pick).convert("RGB"), pick
    return None, ""


def verdict(img):
    res = reg.identify(img)
    if res["status"] == "exact":
        st.success("EXACT MATCH — byte-identical to a registered asset.")
    elif res["status"] == "derived":
        st.warning(f"MODIFIED COPY — visually matches a registered asset "
                   f"(Hamming distance {res['distance']}/256, threshold {MATCH_THRESHOLD}).")
    else:
        st.error(f"NO PROVENANCE FOUND — nearest distance {res['distance']}/256 "
                 f"exceeds the threshold of {MATCH_THRESHOLD}.")
    return res


def exif_of(img_name_or_img) -> dict:
    try:
        ex = img_name_or_img.getexif()
        tags = {0x013B: "Artist", 0x0131: "Software", 0x010E: "ImageDescription",
                0x0132: "DateTime", 0x010F: "Make", 0x0110: "Model"}
        return {tags[k]: str(v) for k, v in ex.items() if k in tags}
    except Exception:
        return {}


(t_verify, t_attack, t_meta, t_browse, t_reg, t_tamper, t_bench) = st.tabs([
    "1. Verify an image", "2. Attack lab", "3. Metadata vs ours",
    "4. Browse lineages", "5. Register derivative", "6. Tamper test", "7. Benchmark"])

# ------------------------------------------------------------------ verify
with t_verify:
    st.write("Upload any image (even a screenshot with all metadata stripped). The system "
             "recovers its registered source and proves the lineage.")
    img, name = pick_image("verify")
    if img is not None:
        c1, c2 = st.columns([1, 3])
        c1.image(img, caption=f"Query image {name}", use_container_width=True)
        with c2:
            res = verdict(img)
            st.code(f"perceptual hash: {phash(img)}", language=None)
            cand = reg.nearest(img, 3)
            st.caption("Closest registered assets (Hamming distance of 256): " + ", ".join(
                f"{reg.nodes[n]['manifest']['creator']} / {reg.nodes[n]['manifest']['tool']} = {d}"
                for d, n in cand) + ".  Unrelated images are typically around 120-130.")
            if res["node"]:
                m = reg.nodes[res["node"]]["manifest"]
                st.write(f"Matched registered asset by **{m['creator']}** ({m['tool']}).")
        if res["node"]:
            st.markdown("##### Query vs the registered asset it matched")
            a, b = st.columns(2)
            a.image(img, caption="Query", use_container_width=True)
            b.image(reg.image(res["node"]), caption="Registered asset", use_container_width=True)
            show_chain(res["node"], "Matched asset")

# ------------------------------------------------------------------ attack lab
with t_attack:
    st.write("Pick a registered image, apply a transformation, and see how the "
             "fingerprint distance changes. Everything below the threshold is still recognised.")
    node = st.selectbox("Registered asset", list(reg.nodes), key="al_node",
                        format_func=lambda n: f"{n[:10]}…  {reg.nodes[n]['manifest']['creator']} / "
                                              f"{reg.nodes[n]['manifest']['tool']}")
    src = reg.image(node)
    att = st.selectbox("Transformation", list(attacks.ATTACKS), index=1)
    out = attacks.ATTACKS[att](src)
    d = hamming(phash(out), reg.nodes[node]["manifest"]["phash"])
    c1, c2 = st.columns(2)
    c1.image(src, caption="Registered", use_container_width=True)
    c2.image(out, caption=f"After: {att}", use_container_width=True)
    st.metric("Hamming distance to registered fingerprint", f"{d} / 256",
              delta=f"threshold {MATCH_THRESHOLD}", delta_color="off")
    st.progress(min(d / 128, 1.0), text="0 = identical · 128 ≈ unrelated image")
    if d <= MATCH_THRESHOLD:
        st.success("Still recognised as a derivative of this asset.")
    else:
        st.error("Distance above threshold — provenance would be lost.")
    if st.button("Run ALL transformations on this asset"):
        rows = []
        for a, fn in attacks.ATTACKS.items():
            dd = hamming(phash(fn(src)), reg.nodes[node]["manifest"]["phash"])
            rows.append({"Transformation": a, "Distance (of 256)": dd,
                         "Recognised": "yes" if dd <= MATCH_THRESHOLD else "NO"})
        st.table(rows)

# ------------------------------------------------------------------ metadata vs ours
with t_meta:
    st.write("Metadata (EXIF / C2PA) lives inside the file and disappears when an image is "
             "screenshotted, converted or re-uploaded. Compare both approaches on the same file.")
    img, name = pick_image("meta")
    st.caption("Try `08_with_metadata.jpg` (has metadata) and then `02_screenshot.jpg` (stripped).")
    if img is not None:
        meta = exif_of(img)
        L, R = st.columns(2)
        with L:
            st.markdown("#### Metadata-only approach")
            if meta:
                st.success("Metadata found")
                st.json(meta)
            else:
                st.error("No metadata — provenance cannot be established.")
        with R:
            st.markdown("#### Our approach")
            res = verdict(img)
            if res["node"]:
                m = reg.nodes[res["node"]]["manifest"]
                ok, _ = reg.verify_chain(res["node"])
                st.write(f"Creator: **{m['creator']}**, tool: **{m['tool']}**, "
                         f"lineage {'verified ✅' if ok else 'BROKEN ❌'}")

# ------------------------------------------------------------------ browse
with t_browse:
    roots = reg.roots()
    sel = st.selectbox("Root asset", roots, key="br",
                       format_func=lambda r: f"{r[:12]}…  ({reg.nodes[r]['manifest']['note']})")
    if sel:
        gen, cur = 0, [sel]
        while cur:
            st.markdown(f"**Generation {gen}**")
            cols = st.columns(max(len(cur), 1))
            for col, nid in zip(cols, cur):
                m = reg.nodes[nid]["manifest"]
                col.image(reg.image(nid), width=180, caption=f"{m['creator']} · {m['tool']}")
            cur = [c for n in cur for c in reg.children(n)]
            gen += 1

# ------------------------------------------------------------------ register
with t_reg:
    st.write("Register a new derivative: it is signed and linked to its parent "
             "(auto-detected from the image unless no close parent exists).")
    new, name = pick_image("reg")
    who = st.text_input("Creator name", "Charlie (demo)")
    tool = st.text_input("Tool / model", "img2img")
    parent_mode = st.radio("Parent", ["Auto-detect", "New root (no parent)", "Choose manually"],
                           horizontal=True, key="pm")
    if new is not None:
        new = new.copy()
        new.thumbnail((512, 512))
        st.image(new, width=260)
        near = reg.nearest(new, 1) if reg.nodes else []
        auto = near[0][1] if near and near[0][0] <= MATCH_THRESHOLD else None
        if parent_mode == "Auto-detect":
            parent = auto
            st.info(f"Auto-detected parent: `{auto[:12]}…` (distance {near[0][0]})" if auto
                    else "No close parent found, so this will be registered as a new root.")
        elif parent_mode == "New root (no parent)":
            parent = None
            st.info("Will be registered as a new root (e.g. a freshly generated AI image).")
        else:
            parent = st.selectbox("Parent node", list(reg.nodes), key="pn",
                                  format_func=lambda n: f"{n[:10]}…  {reg.nodes[n]['manifest']['creator']} / "
                                                        f"{reg.nodes[n]['manifest']['tool']}")
            st.image(reg.image(parent), width=160, caption="Chosen parent")
        note = st.text_input("Note (e.g. the prompt)", "registered via demo UI")
        if st.button("Sign & register"):
            nid = reg.register(new, Identity(who, DATA / "keys"), tool, parent, note)
            st.success(f"Registered node {nid[:16]}…")
            show_chain(nid, "New node")
            st.caption("Lineage extended. Use *Reset demo data* in the sidebar to restore the original registry.")

# ------------------------------------------------------------------ tamper
with t_tamper:
    st.write("Simulate attackers editing the registry. Verification must fail for the forged "
             "node **and every descendant**. All attacks are reverted afterwards.")
    leaf_opts = [n for n in reg.nodes if not reg.children(n)]
    leaf = st.selectbox("Leaf asset", leaf_opts, key="t", format_func=lambda r: f"{r[:12]}…")
    mode = st.radio("Attack", [
        "Forge the creator of the parent (claim someone else made it)",
        "Replace the stored image of the parent with a different picture",
        "Re-attach the leaf to a different parent (rewrite history)"], key="tm")
    if st.button("Launch attack"):
        victim = reg.nodes[leaf]["manifest"]["parent"]
        backup_nodes = copy.deepcopy(reg.nodes)
        img_path = reg.assets / f"{victim}.png"
        backup_img = img_path.read_bytes()
        try:
            if mode.startswith("Forge"):
                reg.nodes[victim]["manifest"]["creator"] = "Mallory"
            elif mode.startswith("Replace"):
                from provenance import synth
                synth.base_image(777).save(img_path)
            else:
                other = [r for r in reg.roots() if r != reg.chain(leaf)[-1]][0]
                reg.nodes[leaf]["manifest"]["parent"] = other
            show_chain(leaf, "After attack")
        finally:
            reg.nodes = backup_nodes
            img_path.write_bytes(backup_img)
        st.caption("Registry restored — nothing was permanently changed.")
    ok, _ = reg.verify_chain(leaf)
    st.caption(f"Current (untampered) state of this lineage: {'verified ✅' if ok else 'broken ❌'}")

# ------------------------------------------------------------------ benchmark
with t_bench:
    rj = RESULTS / "results.json"
    if st.button("Re-run benchmark (≈ 1 min)"):
        with st.spinner("Running evaluate.py …"):
            subprocess.run([sys.executable, str(ROOT / "evaluate.py")], cwd=ROOT, check=False)
    if rj.exists():
        r = json.loads(rj.read_text())
        c = st.columns(4)
        c[0].metric("Registered nodes", r["nodes"])
        c[1].metric("Parent recovery", f"{r['parent_recovery_pct']:.1f}%")
        c[2].metric("False-match rate", f"{r['fpr_at_threshold']:.1f}%")
        c[3].metric("Tamper detected", "yes" if r["tamper_detected"] else "NO")
        st.table([{"Transformation": k, "Correct node found (top-1)": f"{v:.1f}%"}
                  for k, v in r["robustness_top1_pct"].items()])
        a, b = st.columns(2)
        if (RESULTS / "robustness.png").exists():
            a.image(str(RESULTS / "robustness.png"))
        if (RESULTS / "threshold.png").exists():
            b.image(str(RESULTS / "threshold.png"))
    else:
        st.info("No results yet. Click the button above or run `python evaluate.py`.")
