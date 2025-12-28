import io
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Genome Engineering Virtual Lab (Workshop)", page_icon="🧬", layout="wide")

# ============================
# Data models (simulated)
# ============================
@dataclass
class Guide:
    name: str
    seq: str
    pam: str
    on_target: str
    off_target: str
    cut_distance_bp: int
    note: str

@dataclass
class SsODN:
    name: str
    left_arm_nt: int
    right_arm_nt: int
    pam_block: bool
    centered: bool
    note: str
    seq_preview: str

@dataclass
class BulkResult:
    name: str
    indel_range: Tuple[int, int]
    frameshift_range: Tuple[int, int]
    hdr_range: Tuple[int, int]
    confidence: str
    note: str

# ============================
# Simulated content library
# ============================
GENE_LIBRARY = {
    "HBB (example SNP KI)": dict(
        gene="HBB",
        edit_type="SNP knock-in",
        variant="E6V (training example)",
        locus_note="Classic SNP example for teaching (not a real design tool).",
    ),
    "TP53 (example KO)": dict(
        gene="TP53",
        edit_type="Knockout",
        variant="Frameshift KO (training example)",
        locus_note="Robust KO example for teaching (not a real design tool).",
    ),
}

GUIDES = {
    "Knockout": [
        Guide("Guide A (tempting)", "GAGTCTGACTGCGCTGCTGA", "NGG", "High", "High", 0,
              "Cuts early exon but off-target risk is high (training trade-off)."),
        Guide("Guide B (balanced) ✅", "CCTGAGGTTGGCTCTGACTA", "NGG", "High", "Low", 0,
              "Strong on-target with low off-target risk (good default)."),
        Guide("Guide C (safe but weak)", "TTGCTGCTGAGGTGTTTCCA", "NGG", "Low", "Low", 0,
              "Very safe but lower activity; may under-edit in iPSCs."),
    ],
    "SNP knock-in": [
        Guide("Guide A (high score, far) ❌", "GCTGGTGGTCTACCCTTGGG", "NGG", "High", "Low", 26,
              "Great score but cut is far from SNP → HDR drops hard."),
        Guide("Guide B (ok, close) ⚠️", "CTGACTCCTGAGGAGAAGTC", "NGG", "Med", "Low", 11,
              "Acceptable; HDR possible but expect lower KI rate."),
        Guide("Guide C (good, very close) ✅", "CAGGTTGGTATCAAGGTTAC", "NGG", "High", "Med", 3,
              "Best teaching choice: very close cut → strong HDR potential."),
    ],
}

SSODNS = {
    "SNP knock-in": [
        SsODN("ssODN A (looks ok, flawed) ❌", 60, 60, False, True,
              "No PAM blocking → re-cutting risk after HDR.",
              "…[60nt]…(SNP)……[60nt]… (PAM intact)"),
        SsODN("ssODN B (workshop standard) ✅", 65, 65, True, True,
              "Centered edit + PAM/seed block → stable KI.",
              "…[65nt]…(SNP + silent PAM block)…[65nt]…"),
        SsODN("ssODN C (off-center) ⚠️", 90, 40, True, False,
              "Edit not centered → weaker HDR and asymmetric repair.",
              "…[90nt]…(SNP + PAM block)…[40nt]… (off-center)"),
    ]
}

BULK_TEMPLATES = {
    "Knockout": [
        BulkResult("Bulk A (borderline)", (15, 30), (45, 60), (0, 0), "Med",
                   "Editing detected, but WT remains high; cloning is a gamble."),
        BulkResult("Bulk B (good)", (35, 65), (60, 80), (0, 0), "High",
                   "Strong KO signal; worth proceeding to single-cell cloning."),
    ],
    "SNP knock-in": [
        BulkResult("Bulk A (borderline HDR)", (25, 55), (45, 65), (2, 8), "Med",
                   "Some HDR, but expect many WT/indel clones."),
        BulkResult("Bulk B (good HDR)", (25, 55), (45, 65), (8, 20), "High",
                   "HDR in a workable range; cloning is justified."),
    ],
}

CLONE_POOLS = {
    "Knockout_good": [
        ("WT", "Reject", "WT allele; no disruptive indel."),
        ("Het", "Recheck", "One allele edited; confirm frameshift vs in-frame."),
        ("Hom", "Keep", "Biallelic disruptive indel likely; proceed to QC."),
        ("In-frame", "Reject", "In-frame indel; protein may still function."),
        ("Mosaic", "Reject", "Mixed alleles; not clonal."),
        ("Failed", "Recheck", "Bad trace; repeat PCR/Sanger."),
    ],
    "Knockout_borderline": [
        ("WT", "Reject", "WT allele dominates; pool was under-edited."),
        ("WT", "Reject", "WT allele dominates; pool was under-edited."),
        ("Het", "Recheck", "One allele edited; confirm disruptive."),
        ("In-frame", "Reject", "In-frame indel; not a KO."),
        ("Failed", "Recheck", "Bad trace; repeat."),
        ("Mosaic", "Reject", "Mixed alleles."),
    ],
    "KI_good": [
        ("WT", "Reject", "No HDR; WT allele."),
        ("Het", "Keep", "Precise HDR on one allele; good candidate."),
        ("Het", "Keep", "Precise HDR + PAM block; strong candidate."),
        ("Partial", "Reject", "Partial integration/indel near cut."),
        ("Mosaic", "Reject", "Mixed alleles; not clean."),
        ("Failed", "Recheck", "Repeat genotyping."),
    ],
    "KI_borderline": [
        ("WT", "Reject", "WT dominates; HDR rare here."),
        ("WT", "Reject", "WT dominates; HDR rare here."),
        ("Het", "Recheck", "Possible HDR; verify with junction PCR/Sanger."),
        ("Partial", "Reject", "Partial outcome; not acceptable."),
        ("Mosaic", "Reject", "Mixed alleles."),
        ("Failed", "Recheck", "Repeat genotyping."),
    ],
}

# ============================
# State init
# ============================
def init_state():
    defaults = dict(
        project_locked=False,
        project_name=None,
        gene_choice=None,
        gene=None,
        edit_type=None,
        variant=None,
        design_locked=False,
        guide_choice=None,
        ssodn_choice=None,
        delivery_locked=False,
        confluency="Optimal (70–80%) ✅",
        tryple_time="6–7 min ✅",
        centrifuge_ok="Yes (300 g, 5 min) ✅",
        pellet_found="Yes ✅",
        aspirate_tool="Pasteur pipette ✅",
        buffer_choice="R buffer ✅",
        rna_cas_ratio=1.2,
        buffer_e_added="Yes ✅",
        bubbles="No ✅",
        neon_program="1200 V • 30 ms • 1 pulse ✅",
        recovery_media="StemFlex + CloneR ✅",
        coating="Geltrex (pre-coated) ✅",
        density="Optimal ✅",
        bulk_locked=False,
        bulk_decision=None,
        bulk_selected=None,
        plate_locked=False,
        plate_map=None,
        clones_locked=False,
        clone_table=None,
        selected_clones=[],
        report_text=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def reset_all():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

init_state()

# ============================
# Scoring engine
# ============================
def delivery_scores():
    viability = 85
    delivery_eff = 70
    stress = 0

    if st.session_state.confluency == "Too low (<50%)":
        viability -= 10; delivery_eff -= 10; stress += 10
    elif st.session_state.confluency == "Too high (>90%)":
        viability -= 15; delivery_eff -= 15; stress += 15

    if st.session_state.tryple_time == "3 min":
        viability -= 5; delivery_eff -= 15; stress += 10
    elif st.session_state.tryple_time == "10 min":
        viability -= 20; delivery_eff -= 5; stress += 20

    if st.session_state.centrifuge_ok == "No (wrong speed/time)":
        viability -= 10; delivery_eff -= 10; stress += 10

    if st.session_state.pellet_found == "No":
        viability -= 25; delivery_eff -= 25; stress += 25

    if st.session_state.aspirate_tool == "Serological pipette":
        viability -= 15; delivery_eff -= 10; stress += 15

    if st.session_state.buffer_choice == "PBS":
        viability -= 20; delivery_eff -= 15; stress += 20

    ratio = float(st.session_state.rna_cas_ratio)
    if ratio < 0.9:
        delivery_eff -= 20; stress += 5
    elif ratio > 1.7:
        viability -= 10; delivery_eff -= 5; stress += 10

    if st.session_state.buffer_e_added == "No":
        viability -= 15; delivery_eff -= 15; stress += 15

    if st.session_state.bubbles == "Yes":
        viability -= 10; delivery_eff -= 25; stress += 20

    if st.session_state.neon_program == "Custom (too harsh)":
        viability -= 25; delivery_eff += 5; stress += 30
    elif st.session_state.neon_program == "Custom (too mild)":
        delivery_eff -= 20; stress += 5

    if st.session_state.recovery_media == "StemFlex (no CloneR)":
        viability -= 10; stress += 10
    else:
        viability += 5

    if st.session_state.coating != "Geltrex (pre-coated) ✅":
        viability -= 10; stress += 10

    if st.session_state.density == "Too sparse":
        viability -= 10; delivery_eff -= 5; stress += 10
    elif st.session_state.density == "Too dense":
        delivery_eff -= 5; stress += 5

    viability = int(max(0, min(100, round(viability))))
    delivery_eff = int(max(0, min(100, round(delivery_eff))))
    stress = int(max(0, min(100, round(stress))))
    return viability, delivery_eff, stress

def get_selected_guide():
    if not st.session_state.guide_choice:
        return None
    for g in GUIDES.get(st.session_state.edit_type, []):
        if g.name == st.session_state.guide_choice:
            return g
    return None

def get_selected_ssodn():
    if st.session_state.edit_type != "SNP knock-in":
        return None
    if not st.session_state.ssodn_choice:
        return None
    for s in SSODNS["SNP knock-in"]:
        if s.name == st.session_state.ssodn_choice:
            return s
    return None

def design_score(edit_type):
    dq = 70
    hdr_bonus = 0
    g = get_selected_guide()
    if g is None:
        return 0, 0

    dq += {"High": 15, "Med": 5, "Low": -10}.get(g.on_target, 0)
    dq += {"Low": 10, "Med": 0, "High": -15}.get(g.off_target, 0)

    if edit_type == "SNP knock-in":
        if g.cut_distance_bp <= 5:
            dq += 15; hdr_bonus += 10
        elif g.cut_distance_bp <= 12:
            dq += 5; hdr_bonus += 3
        else:
            dq -= 20; hdr_bonus -= 5

        s = get_selected_ssodn()
        if s is not None:
            dq += 8 if s.centered else -10
            if s.pam_block:
                dq += 12; hdr_bonus += 6
            else:
                dq -= 15; hdr_bonus -= 6

    dq = int(max(0, min(100, round(dq))))
    return dq, hdr_bonus

def choose_bulk_outcome():
    edit_type = st.session_state.edit_type
    viability, delivery_eff, _ = delivery_scores()
    dq, hdr_bonus = design_score(edit_type)

    if edit_type == "Knockout":
        good = delivery_eff >= 65 and viability >= 65 and dq >= 65
        template = BULK_TEMPLATES["Knockout"][1 if good else 0]
        indel_delta = int(round((delivery_eff - 70) / 10))
        fs_delta = int(round((dq - 70) / 20))
        def adj(r, d): return (max(0, r[0] + d), min(100, r[1] + d))
        return BulkResult(template.name, adj(template.indel_range, indel_delta), adj(template.frameshift_range, fs_delta), (0,0), template.confidence, template.note)
    else:
        good = (delivery_eff >= 60 and viability >= 60 and dq >= 70 and hdr_bonus >= 5)
        template = BULK_TEMPLATES["SNP knock-in"][1 if good else 0]
        indel_delta = int(round((delivery_eff - 70) / 10))
        fs_delta = int(round((dq - 70) / 20))
        hdr_delta = int(round(hdr_bonus / 5))
        def adj(r, d): return (max(0, r[0] + d), min(100, r[1] + d))
        return BulkResult(template.name, adj(template.indel_range, indel_delta), adj(template.frameshift_range, fs_delta), adj(template.hdr_range, hdr_delta), template.confidence, template.note)

def generate_plate_map(viability):
    rows = list("ABCDEFGH")
    cols = list(range(1, 13))
    p = max(0.05, min(0.55, 0.15 + (viability - 50) / 200))
    data = []
    for _r in rows:
        row = []
        for _c in cols:
            x = random.random()
            if x < p:
                row.append("🌱")
            elif x < p + 0.10:
                row.append("⚪")
            else:
                row.append("💀")
        data.append(row)
    df = pd.DataFrame(np.array(data).reshape(8,12), index=rows, columns=[str(c) for c in cols])
    return df

def generate_clone_table(edit_type, bulk_name):
    if edit_type == "Knockout":
        key = "Knockout_good" if "good" in bulk_name.lower() else "Knockout_borderline"
    else:
        key = "KI_good" if "good" in bulk_name.lower() else "KI_borderline"

    pool = CLONE_POOLS[key]
    clones = []
    for i in range(1, 9):
        call, verdict, comment = random.choice(pool)
        if edit_type == "Knockout":
            pcr = "Shift" if call in ("Het", "Hom", "In-frame", "Mosaic") else ("WT" if call == "WT" else "Ambiguous")
            sanger = "Hom (likely frameshift)" if call == "Hom" else call
        else:
            pcr = "Shift" if call in ("Het", "Partial", "Mosaic") else ("WT" if call == "WT" else "Ambiguous")
            sanger = call
        clones.append(dict(Clone=f"C{i:02d}", PCR=pcr, Sanger=sanger, Verdict=verdict, Comment=comment))
    return pd.DataFrame(clones)

def locked_badge(x):
    return "🔒 Locked" if x else "🟢 Editable"

def require_project():
    if not st.session_state.project_locked:
        st.warning("Complete **Project Definition** first and lock it to continue.")
        st.stop()

# ============================
# UI
# ============================
with st.sidebar:
    st.markdown("## Controls")
    st.button("🔄 Reset everything", on_click=reset_all, use_container_width=True)
    st.markdown("---")
    st.markdown("## Progress")
    steps = [
        ("1) Project", st.session_state.project_locked),
        ("2) Design", st.session_state.design_locked),
        ("3) Delivery", st.session_state.delivery_locked),
        ("4) Bulk Analysis", st.session_state.bulk_locked),
        ("5) Single Cells", st.session_state.plate_locked),
        ("6) Clone QC", st.session_state.clones_locked),
        ("7) Debrief", st.session_state.report_text is not None),
    ]
    for name, done in steps:
        st.write(f"{'✅' if done else '⬜'} {name}")

st.title("🧬 Genome Engineering Virtual Training Lab")
st.caption("End-to-end simulation: **Design → Delivery → Bulk analysis → Single cell clones → Clone QC → Final report**")

tabs = st.tabs(["1) Project", "2) Design", "3) Delivery", "4) Bulk Analysis", "5) Single Cells", "6) Clone QC", "7) Debrief"])

# TAB 1
with tabs[0]:
    st.subheader("1) Project Definition")
    st.write(f"Status: **{locked_badge(st.session_state.project_locked)}**")

    st.session_state.project_name = st.text_input("Project name", value=st.session_state.project_name or "Workshop_Project_01", disabled=st.session_state.project_locked)
    st.session_state.gene_choice = st.selectbox(
        "Choose a training project",
        options=list(GENE_LIBRARY.keys()),
        index=0 if st.session_state.gene_choice is None else list(GENE_LIBRARY.keys()).index(st.session_state.gene_choice),
        disabled=st.session_state.project_locked,
    )

    info = GENE_LIBRARY[st.session_state.gene_choice]
    st.session_state.gene = info["gene"]
    st.session_state.edit_type = info["edit_type"]
    st.session_state.variant = info["variant"]

    st.info(f"**Gene:** {st.session_state.gene}\n\n**Edit type:** {st.session_state.edit_type}\n\n**Goal:** {st.session_state.variant}\n\n{info['locus_note']}")

    st.code(
        f"Project: {st.session_state.project_name}\nCell type: iPSC\nGene: {st.session_state.gene}\nEdit: {st.session_state.edit_type}\nGoal: {st.session_state.variant}",
        language="text",
    )

    if not st.session_state.project_locked:
        if st.button("🔒 Lock Project Definition", use_container_width=True):
            st.session_state.project_locked = True
            st.success("Project locked. Move to **Design**.")
            st.rerun()
    else:
        st.success("Project is locked. Continue to **Design**.")

# TAB 2
with tabs[1]:
    require_project()
    st.subheader("2) Design (gRNA + ssODN)")
    st.write(f"Status: **{locked_badge(st.session_state.design_locked)}**")

    g_list = GUIDES[st.session_state.edit_type]
    g_names = [g.name for g in g_list]
    if st.session_state.guide_choice is None:
        st.session_state.guide_choice = g_names[1] if len(g_names) > 1 else g_names[0]

    st.session_state.guide_choice = st.radio("Pick ONE guide (you'll 'order' it)", options=g_names, index=g_names.index(st.session_state.guide_choice), disabled=st.session_state.design_locked)
    g = get_selected_guide()
    st.markdown("**Guide Card**")
    st.code(
        f"{g.name}\nSequence: {g.seq}\nPAM: {g.pam}\nOn-target: {g.on_target}\nOff-target risk: {g.off_target}\nCut distance to edit: {g.cut_distance_bp} bp\nNote: {g.note}",
        language="text",
    )

    if st.session_state.edit_type == "SNP knock-in":
        st.markdown("### ssODN selection")
        s_list = SSODNS["SNP knock-in"]
        s_names = [s.name for s in s_list]
        if st.session_state.ssodn_choice is None:
            st.session_state.ssodn_choice = s_names[1]
        st.session_state.ssodn_choice = st.radio("Pick ONE ssODN template", options=s_names, index=s_names.index(st.session_state.ssodn_choice), disabled=st.session_state.design_locked)
        s = get_selected_ssodn()
        st.markdown("**ssODN Card**")
        st.code(
            f"{s.name}\nLeft arm: {s.left_arm_nt} nt\nRight arm: {s.right_arm_nt} nt\nCentered edit: {s.centered}\nPAM/seed block: {s.pam_block}\nNote: {s.note}\nPreview: {s.seq_preview}",
            language="text",
        )
    else:
        st.info("Knockout selected → ssODN not required.")

    dq, hdr_bonus = design_score(st.session_state.edit_type)
    st.markdown("### Design quality meter")
    st.progress(dq / 100)
    st.write(f"Design quality: **{dq}/100**")
    if st.session_state.edit_type == "SNP knock-in":
        st.write(f"HDR bonus (from design): **{hdr_bonus}**")

    if not st.session_state.design_locked:
        if st.button("🔒 Lock Design (Order reagents)", use_container_width=True):
            st.session_state.design_locked = True
            st.success("Design locked. Continue to **Delivery**.")
            st.rerun()
    else:
        st.success("Design is locked. Continue to **Delivery**.")

# TAB 3
with tabs[2]:
    require_project()
    if not st.session_state.design_locked:
        st.warning("Lock **Design** first before delivery.")
        st.stop()

    st.subheader("3) Delivery (RNP electroporation – Neon)")
    st.write(f"Status: **{locked_badge(st.session_state.delivery_locked)}**")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### Cell preparation")
        st.session_state.confluency = st.radio("Confluency", ["Too low (<50%)", "Optimal (70–80%) ✅", "Too high (>90%)"],
                                               index=["Too low (<50%)","Optimal (70–80%) ✅","Too high (>90%)"].index(st.session_state.confluency),
                                               disabled=st.session_state.delivery_locked)
        st.session_state.tryple_time = st.radio("TrypLE time", ["3 min", "6–7 min ✅", "10 min"],
                                                index=["3 min","6–7 min ✅","10 min"].index(st.session_state.tryple_time),
                                                disabled=st.session_state.delivery_locked)
        st.session_state.centrifuge_ok = st.radio("Centrifugation", ["Yes (300 g, 5 min) ✅", "No (wrong speed/time)"],
                                                  index=["Yes (300 g, 5 min) ✅","No (wrong speed/time)"].index(st.session_state.centrifuge_ok),
                                                  disabled=st.session_state.delivery_locked)
    with col2:
        st.markdown("### Pellet handling")
        st.session_state.pellet_found = st.radio("Pellet identified?", ["Yes ✅", "No"],
                                                 index=["Yes ✅","No"].index(st.session_state.pellet_found),
                                                 disabled=st.session_state.delivery_locked)
        st.session_state.aspirate_tool = st.radio("Remove supernatant with…", ["Pasteur pipette ✅", "Serological pipette"],
                                                  index=["Pasteur pipette ✅","Serological pipette"].index(st.session_state.aspirate_tool),
                                                  disabled=st.session_state.delivery_locked)
        st.session_state.buffer_choice = st.radio("Resuspend in…", ["R buffer ✅", "PBS"],
                                                  index=["R buffer ✅","PBS"].index(st.session_state.buffer_choice),
                                                  disabled=st.session_state.delivery_locked)
        st.session_state.rna_cas_ratio = st.slider("sgRNA : Cas9 (molar)", 0.5, 2.0, float(st.session_state.rna_cas_ratio), 0.1,
                                                   disabled=st.session_state.delivery_locked)
    with col3:
        st.markdown("### Neon + Recovery")
        st.session_state.buffer_e_added = st.radio("Electrolytic Buffer E added?", ["Yes ✅", "No"],
                                                   index=["Yes ✅","No"].index(st.session_state.buffer_e_added),
                                                   disabled=st.session_state.delivery_locked)
        st.session_state.bubbles = st.radio("Bubbles in tip?", ["No ✅", "Yes"],
                                            index=["No ✅","Yes"].index(st.session_state.bubbles),
                                            disabled=st.session_state.delivery_locked)
        st.session_state.neon_program = st.radio("Program", ["1200 V • 30 ms • 1 pulse ✅", "Custom (too harsh)", "Custom (too mild)"],
                                                 index=["1200 V • 30 ms • 1 pulse ✅","Custom (too harsh)","Custom (too mild)"].index(st.session_state.neon_program),
                                                 disabled=st.session_state.delivery_locked)
        st.session_state.recovery_media = st.radio("Recovery medium", ["StemFlex + CloneR ✅", "StemFlex (no CloneR)"],
                                                   index=["StemFlex + CloneR ✅","StemFlex (no CloneR)"].index(st.session_state.recovery_media),
                                                   disabled=st.session_state.delivery_locked)
        st.session_state.coating = st.radio("Coating", ["Geltrex (pre-coated) ✅", "Matrigel", "Uncoated"],
                                            index=["Geltrex (pre-coated) ✅","Matrigel","Uncoated"].index(st.session_state.coating),
                                            disabled=st.session_state.delivery_locked)
        st.session_state.density = st.radio("Plating density", ["Optimal ✅", "Too sparse", "Too dense"],
                                            index=["Optimal ✅","Too sparse","Too dense"].index(st.session_state.density),
                                            disabled=st.session_state.delivery_locked)

    viability, delivery_eff, stress = delivery_scores()
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted viability", f"{viability}/100")
    c2.metric("Predicted delivery/cutting", f"{delivery_eff}/100")
    c3.metric("Stress score (hidden in real life)", f"{stress}/100")

    if not st.session_state.delivery_locked:
        if st.button("🔒 Lock Delivery Run", use_container_width=True):
            st.session_state.delivery_locked = True
            st.success("Delivery locked. Continue to **Bulk Analysis**.")
            st.rerun()
    else:
        st.success("Delivery is locked. Continue to **Bulk Analysis**.")

# TAB 4
with tabs[3]:
    require_project()
    if not st.session_state.delivery_locked:
        st.warning("Lock **Delivery** first.")
        st.stop()

    st.subheader("4) Bulk Edit Analysis (PCR + Sanger)")
    st.write(f"Status: **{locked_badge(st.session_state.bulk_locked)}**")

    if st.session_state.bulk_selected is None:
        bulk = choose_bulk_outcome()
        st.session_state.bulk_selected = bulk.__dict__
    bulk = BulkResult(**st.session_state.bulk_selected)

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("### Simulated chromatogram (messy on purpose)")
        np.random.seed(7)
        x = np.linspace(0, 100, 400)
        base = np.sin(x / 6) * 0.25 + 0.5
        noise = np.random.normal(0, 0.06, size=x.shape)
        y = np.clip(base + noise, 0, 1)

        fig = plt.figure(figsize=(8, 2.2))
        plt.plot(x, y)
        plt.ylim(0, 1.05)
        plt.title("Chromatogram-like signal")
        plt.xlabel("Base position (arbitrary)")
        plt.ylabel("Signal")
        st.pyplot(fig, clear_figure=True)

    with col2:
        st.markdown("### ICE/TIDE-like summary (simulated)")
        st.metric("Estimated indels", f"{bulk.indel_range[0]}–{bulk.indel_range[1]}%")
        st.metric("Frameshift among indels", f"{bulk.frameshift_range[0]}–{bulk.frameshift_range[1]}%")
        if st.session_state.edit_type == "SNP knock-in":
            st.metric("Estimated HDR", f"{bulk.hdr_range[0]}–{bulk.hdr_range[1]}%")
        st.write(f"Confidence: **{bulk.confidence}**")
        st.info(bulk.note)

        fig2 = plt.figure(figsize=(6.5, 2.6))
        indel_mid = int((bulk.indel_range[0] + bulk.indel_range[1]) / 2)
        fs_mid = int((bulk.frameshift_range[0] + bulk.frameshift_range[1]) / 2)
        hdr_mid = int((bulk.hdr_range[0] + bulk.hdr_range[1]) / 2)
        labels = ["Indels", "Frameshift*", "HDR" if st.session_state.edit_type=="SNP knock-in" else "—"]
        vals = [indel_mid, fs_mid, hdr_mid if st.session_state.edit_type=="SNP knock-in" else 0]
        plt.bar(labels, vals)
        plt.ylim(0, 100)
        plt.title("Midpoint summary")
        st.pyplot(fig2, clear_figure=True)
        st.caption("*Frameshift% is among indels.")

    st.markdown("### Decision gate")
    if not st.session_state.bulk_locked:
        st.session_state.bulk_decision = st.radio("Based on bulk, you will…", ["Proceed to single-cell cloning ✅", "Stop & redesign ❌"],
                                                  index=0 if st.session_state.bulk_decision is None else ["Proceed to single-cell cloning ✅","Stop & redesign ❌"].index(st.session_state.bulk_decision))
        if st.button("🔒 Lock Bulk Decision", use_container_width=True):
            st.session_state.bulk_locked = True
            st.success("Bulk decision locked. Continue to **Single Cells**.")
            st.rerun()
    else:
        st.success(f"Bulk decision locked: **{st.session_state.bulk_decision}**")

# TAB 5
with tabs[4]:
    require_project()
    if not st.session_state.bulk_locked:
        st.warning("Lock **Bulk Analysis** first.")
        st.stop()

    st.subheader("5) Single-Cell Cloning (plate simulation)")
    st.write(f"Status: **{locked_badge(st.session_state.plate_locked)}**")

    if "Stop & redesign" in (st.session_state.bulk_decision or ""):
        st.error("You chose **Stop & redesign**. Valid scientific decision.")
        st.info("You can still continue to see what would happen if you cloned anyway (teaching).")

    viability, _, _ = delivery_scores()
    if st.session_state.plate_map is None:
        st.session_state.plate_map = generate_plate_map(viability).to_dict()

    plate_df = pd.DataFrame(st.session_state.plate_map)
    st.dataframe(plate_df, use_container_width=True)
    st.caption("Legend: 🌱 growing | ⚪ empty | 💀 dead")

    growth = (plate_df.values == "🌱").sum()
    dead = (plate_df.values == "💀").sum()
    empty = (plate_df.values == "⚪").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Growing wells", int(growth))
    c2.metric("Dead wells", int(dead))
    c3.metric("Empty wells", int(empty))

    if not st.session_state.plate_locked:
        if st.button("🔒 Lock Plate", use_container_width=True):
            st.session_state.plate_locked = True
            st.success("Plate locked. Continue to **Clone QC**.")
            st.rerun()
    else:
        st.success("Plate locked. Continue to **Clone QC**.")

# TAB 6
with tabs[5]:
    require_project()
    if not st.session_state.plate_locked:
        st.warning("Lock **Single Cells** first.")
        st.stop()

    st.subheader("6) Clone Genotyping & QC")
    st.write(f"Status: **{locked_badge(st.session_state.clones_locked)}**")

    bulk = BulkResult(**st.session_state.bulk_selected)

    if st.session_state.clone_table is None:
        df = generate_clone_table(st.session_state.edit_type, bulk.name)
        st.session_state.clone_table = df.to_dict("records")

    df = pd.DataFrame(st.session_state.clone_table)
    st.dataframe(df, use_container_width=True)

    options = df["Clone"].tolist()
    selected = st.multiselect("Select 1–2 final clones", options=options, default=st.session_state.selected_clones, disabled=st.session_state.clones_locked)
    st.session_state.selected_clones = selected

    if len(selected) > 0:
        st.table(df[df["Clone"].isin(selected)][["Clone","PCR","Sanger","Verdict"]])

    if not st.session_state.clones_locked:
        if st.button("🔒 Lock Clone Selection", use_container_width=True):
            st.session_state.clones_locked = True
            st.success("Clone selection locked. Continue to **Debrief**.")
            st.rerun()
    else:
        st.success("Clone selection locked. Continue to **Debrief**.")

# TAB 7
with tabs[6]:
    require_project()
    if not st.session_state.clones_locked:
        st.warning("Lock **Clone QC** first.")
        st.stop()

    st.subheader("7) Debrief & Final Report")

    if st.session_state.report_text is None:
        g = get_selected_guide()
        s = get_selected_ssodn()
        viability, delivery_eff, stress = delivery_scores()
        dq, hdr_bonus = design_score(st.session_state.edit_type)
        bulk = BulkResult(**st.session_state.bulk_selected)
        clone_df = pd.DataFrame(st.session_state.clone_table)
        selected = st.session_state.selected_clones or []
        selected_df = clone_df[clone_df["Clone"].isin(selected)]

        lines = []
        lines.append("GENOME ENGINEERING VIRTUAL LAB — PROJECT REPORT\n")
        lines.append(f"Project: {st.session_state.project_name}")
        lines.append("Cell type: iPSC")
        lines.append(f"Gene: {st.session_state.gene}")
        lines.append(f"Edit type: {st.session_state.edit_type}")
        lines.append(f"Goal: {st.session_state.variant}\n")

        lines.append("DESIGN")
        lines.append(f"- gRNA: {g.name} | {g.seq} | PAM {g.pam} | Cut distance: {g.cut_distance_bp} bp")
        lines.append(f"- Design quality: {dq}/100")
        if st.session_state.edit_type == "SNP knock-in" and s is not None:
            lines.append(f"- ssODN: {s.name} | Arms {s.left_arm_nt}/{s.right_arm_nt} nt | PAM block: {s.pam_block} | Centered: {s.centered}")
        lines.append("")

        lines.append("DELIVERY (Neon RNP)")
        lines.append(f"- Predicted viability: {viability}/100")
        lines.append(f"- Predicted delivery/cutting: {delivery_eff}/100")
        lines.append(f"- Stress score: {stress}/100\n")

        lines.append("BULK EDIT ANALYSIS")
        lines.append(f"- Outcome: {bulk.name}")
        lines.append(f"- Indels: {bulk.indel_range[0]}–{bulk.indel_range[1]}%")
        lines.append(f"- Frameshift among indels: {bulk.frameshift_range[0]}–{bulk.frameshift_range[1]}%")
        if st.session_state.edit_type == "SNP knock-in":
            lines.append(f"- HDR: {bulk.hdr_range[0]}–{bulk.hdr_range[1]}%")
        lines.append(f"- Decision: {st.session_state.bulk_decision}\n")

        lines.append("SINGLE-CELL CLONING")
        lines.append("- Plate outcome: see plate map (🌱/⚪/💀)\n")

        lines.append("CLONE QC")
        if len(selected) == 0:
            lines.append("- Selected clones: NONE (repeat cloning/genotyping)")
        else:
            lines.append(f"- Selected clones: {', '.join(selected)}")
            for _, row in selected_df.iterrows():
                lines.append(f"  • {row['Clone']}: PCR={row['PCR']} | Sanger={row['Sanger']} | Verdict={row['Verdict']} | {row['Comment']}")
        lines.append("\nREFLECTION")
        lines.append("- One decision that mattered most: ______________________________")
        lines.append("- One thing you'll change next time: _____________________________")
        lines.append("- One failure mode you'll never ignore again: _____________________\n")
        lines.append("NOTE: Workshop simulator for learning. Not for real clinical design use.")

        st.session_state.report_text = "\n".join(lines)

    st.text_area("Report", value=st.session_state.report_text, height=420)

    st.download_button(
        "⬇️ Download report (.txt)",
        data=st.session_state.report_text.encode("utf-8"),
        file_name=f"{st.session_state.project_name}_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
