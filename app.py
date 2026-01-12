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
        delivery_step=0,  # Track current step in delivery protocol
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
        protocol_notes=[],  # Lab notebook entries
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
# Delivery helpers (immersive lab experience)
# ============================
def add_lab_note(note):
    """Add an observation to the lab notebook"""
    if "protocol_notes" not in st.session_state:
        st.session_state.protocol_notes = []
    st.session_state.protocol_notes.append(note)

def show_microscope_view(confluency):
    """Show simulated microscope view of cells"""
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.set_facecolor('#f0f0f0')
    ax.set_title("🔬 Microscope View (10x objective)", fontsize=12, pad=10)
    ax.axis('off')

    # Determine cell density based on confluency
    if "Too low" in confluency:
        num_cells = 15
        color = '#ff9999'
        status = "⚠️ Cells too sparse - suboptimal for electroporation"
    elif "Too high" in confluency:
        num_cells = 60
        color = '#ffcc99'
        status = "⚠️ Overgrown - cells stressed and clumping"
    else:
        num_cells = 35
        color = '#99ff99'
        status = "✅ Healthy, 70-80% confluent - ready for passage"

    # Draw cells
    np.random.seed(42)
    for i in range(num_cells):
        x = np.random.uniform(0.5, 9.5)
        y = np.random.uniform(0.5, 9.5)
        size = np.random.uniform(0.3, 0.5)
        cell = patches.Circle((x, y), size, color=color, alpha=0.7, ec='black', linewidth=0.5)
        ax.add_patch(cell)

    # Add status text
    ax.text(5, 0.5, status, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    return fig

def show_pellet_view(pellet_found):
    """Show tube with pellet visualization"""
    fig, ax = plt.subplots(figsize=(3, 5))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title("🧪 15mL Conical Tube", fontsize=11)

    # Draw tube
    tube = patches.Rectangle((0.4, 0.5), 1.2, 4.5,
                             fill=False, edgecolor='black', linewidth=2)
    ax.add_patch(tube)

    # Draw cap
    cap = patches.Rectangle((0.3, 5.0), 1.4, 0.4,
                            facecolor='#4169E1', edgecolor='black', linewidth=1.5)
    ax.add_patch(cap)

    if "Yes" in pellet_found:
        # Show pellet at bottom
        pellet = patches.Wedge((1, 0.7), 0.5, 0, 180,
                              facecolor='#f5deb3', edgecolor='#8b7355', linewidth=1.5)
        ax.add_patch(pellet)
        ax.text(1, 2.5, "✅ Visible pellet\n~1-2mm diameter\n(~1M cells)",
               ha='center', fontsize=8, style='italic',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    else:
        # Show no pellet
        ax.text(1, 2.5, "❌ No pellet visible!\nCells may be lost\nCheck centrifuge\nsettings",
               ha='center', fontsize=8, color='red',
               bbox=dict(boxstyle='round', facecolor='#ffcccc', alpha=0.7))

    return fig

def show_electroporation_animation(bubbles, program):
    """Show Neon tip with RNP complex"""
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title("⚡ Neon Electroporation Tip", fontsize=11, weight='bold')

    # Draw pipette tip
    tip_x = [0.8, 1.5, 1.5, 0.8]
    tip_y = [5, 5, 1, 1.5]
    ax.fill(tip_x + [1.5, 2.2, 2.2, 1.5],
            tip_y + [5, 5, 1.5, 1],
            color='yellow', alpha=0.3, edgecolor='black', linewidth=2)

    # Draw cell suspension inside
    suspension = patches.Rectangle((0.9, 1.5), 1.2, 3,
                                  facecolor='#ffebcd', alpha=0.6)
    ax.add_patch(suspension)

    # Draw cells
    np.random.seed(10)
    for i in range(12):
        x = np.random.uniform(1.0, 2.0)
        y = np.random.uniform(1.8, 4.2)
        cell = patches.Circle((x, y), 0.08, color='#ff9999', alpha=0.8, ec='red', linewidth=0.5)
        ax.add_patch(cell)

    # Show bubbles if present
    if "Yes" in bubbles:
        for i in range(8):
            bx = np.random.uniform(1.0, 2.0)
            by = np.random.uniform(2.0, 4.5)
            bubble = patches.Circle((bx, by), 0.12, color='white',
                                   alpha=0.8, ec='blue', linewidth=1, linestyle='--')
            ax.add_patch(bubble)
        ax.text(1.5, 0.7, "⚠️ BUBBLES DETECTED!\nMay cause arcing",
               ha='center', fontsize=8, color='red',
               bbox=dict(boxstyle='round', facecolor='#ffcccc'))
    else:
        ax.text(1.5, 0.7, "✅ No bubbles\nReady to pulse",
               ha='center', fontsize=8, color='green',
               bbox=dict(boxstyle='round', facecolor='lightgreen'))

    # Show program settings
    program_text = program.split('✅')[0].strip() if '✅' in program else program
    ax.text(1.5, 5.5, f"Program: {program_text}",
           ha='center', fontsize=7, weight='bold',
           bbox=dict(boxstyle='round', facecolor='lightblue'))

    return fig

def show_recovery_plate(density, coating):
    """Show recovery plate view"""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.set_facecolor('#e8f4f8')
    ax.set_title("🧫 Recovery Plate (6-well)", fontsize=11, weight='bold')
    ax.axis('off')

    # Draw 6-well plate
    well_positions = [(1.5, 5), (5, 5), (8.5, 5), (1.5, 2), (5, 2), (8.5, 2)]

    for i, (x, y) in enumerate(well_positions):
        # Well circle
        well = patches.Circle((x, y), 1, facecolor='white',
                             edgecolor='black', linewidth=2)
        ax.add_patch(well)

        # Coating indication
        if "Geltrex" in coating or "Matrigel" in coating:
            coating_circle = patches.Circle((x, y), 0.95,
                                          facecolor='#e6f3ff', alpha=0.5)
            ax.add_patch(coating_circle)

        # Add cells if this is the experimental well (well 1)
        if i == 0:
            np.random.seed(20)
            if "sparse" in density.lower():
                num_cells = 8
                status_color = '#ffcccc'
                status = "Too sparse"
            elif "dense" in density.lower():
                num_cells = 40
                status_color = '#ffeecc'
                status = "Too dense"
            else:
                num_cells = 20
                status_color = '#ccffcc'
                status = "Optimal"

            for _ in range(num_cells):
                cx = x + np.random.uniform(-0.7, 0.7)
                cy = y + np.random.uniform(-0.7, 0.7)
                if np.sqrt((cx-x)**2 + (cy-y)**2) < 0.9:
                    cell = patches.Circle((cx, cy), 0.08,
                                        color='#ff9999', alpha=0.7, ec='red', linewidth=0.3)
                    ax.add_patch(cell)

            # Label
            ax.text(x, y-1.5, f"Cells plated\n{status}",
                   ha='center', fontsize=7,
                   bbox=dict(boxstyle='round', facecolor=status_color, alpha=0.7))

    # Coating status
    coating_status = "✅ Pre-coated" if "Geltrex" in coating else "⚠️ " + coating
    ax.text(5, 0.5, f"Coating: {coating_status}",
           ha='center', fontsize=9, weight='bold',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    return fig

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

# TAB 3 - IMMERSIVE LAB EXPERIENCE
with tabs[2]:
    require_project()
    if not st.session_state.design_locked:
        st.warning("Lock **Design** first before delivery.")
        st.stop()

    st.subheader("3) 🧪 Delivery Day - RNP Electroporation Protocol")
    st.write(f"Status: **{locked_badge(st.session_state.delivery_locked)}**")

    # Protocol header
    st.markdown("""
    <div style='background-color: #e3f2fd; padding: 15px; border-radius: 5px; border-left: 5px solid #1976d2;'>
    <b>📋 Protocol: iPSC RNP Electroporation using Neon Transfection System</b><br>
    <i>Estimated time: ~90 minutes | Biosafety Level: BSL-2 | Location: TC Room</i><br>
    ⚠️ <b>Critical:</b> Work quickly but carefully - cells are sensitive to room temperature exposure
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Step-by-step protocol workflow
    steps = [
        "1️⃣ Pre-check: Cell Culture Assessment",
        "2️⃣ Cell Harvesting & Centrifugation",
        "3️⃣ Pellet Handling & Resuspension",
        "4️⃣ RNP Complex Assembly",
        "5️⃣ Electroporation Setup",
        "6️⃣ Pulse & Recovery",
    ]

    # Progress indicator
    current_step = min(st.session_state.delivery_step, len(steps)-1)
    progress_cols = st.columns(len(steps))
    for idx, (col, step_name) in enumerate(zip(progress_cols, steps)):
        with col:
            if idx < st.session_state.delivery_step:
                st.markdown(f"<div style='text-align: center; color: green;'>✅<br><small>{step_name}</small></div>", unsafe_allow_html=True)
            elif idx == st.session_state.delivery_step:
                st.markdown(f"<div style='text-align: center; color: blue;'>🔵<br><small><b>{step_name}</b></small></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='text-align: center; color: gray;'>⚪<br><small>{step_name}</small></div>", unsafe_allow_html=True)

    st.markdown("---")

    # STEP 1: Cell Culture Assessment
    if st.session_state.delivery_step == 0 and not st.session_state.delivery_locked:
        st.markdown("### 1️⃣ PRE-CHECK: Cell Culture Assessment")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("""
            **🔬 Task:** Examine your iPSC culture under the microscope
            - Check confluency (optimal: 70-80%)
            - Look for healthy colony morphology
            - Confirm no differentiation or contamination
            """)

            st.session_state.confluency = st.radio(
                "What do you observe under the microscope?",
                ["Too low (<50%)", "Optimal (70–80%) ✅", "Too high (>90%)"],
                index=["Too low (<50%)","Optimal (70–80%) ✅","Too high (>90%)"].index(st.session_state.confluency),
                help="Confluency affects cell health and electroporation efficiency"
            )

            # Real-time feedback
            if "Optimal" in st.session_state.confluency:
                st.success("✅ **Lab supervisor says:** Perfect! Cells look healthy and ready. Proceed to harvesting.")
            elif "Too low" in st.session_state.confluency:
                st.warning("⚠️ **Lab supervisor says:** Hmm, cells are sparse. You can proceed but expect lower yield. Next time, wait longer before passage.")
            else:
                st.error("⚠️ **Lab supervisor says:** Cells are overgrown and stressed. This may reduce viability and transfection efficiency.")

        with col2:
            # Show microscope view
            fig = show_microscope_view(st.session_state.confluency)
            st.pyplot(fig, clear_figure=True)

        if st.button("✅ Proceed to Cell Harvesting", use_container_width=True, type="primary"):
            st.session_state.delivery_step = 1
            add_lab_note(f"T0: Started protocol. Confluency observed: {st.session_state.confluency}")
            st.rerun()

    # STEP 2: Cell Harvesting
    elif st.session_state.delivery_step == 1 and not st.session_state.delivery_locked:
        st.markdown("### 2️⃣ Cell Harvesting & Centrifugation")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            **📝 Protocol Steps:**
            1. Aspirate spent media from culture
            2. Wash with 1mL PBS (pre-warmed, 37°C)
            3. Add 500µL TrypLE Express
            4. Incubate at 37°C
            5. Add 1mL StemFlex to neutralize
            6. Transfer to 15mL conical tube
            7. Centrifuge to pellet cells
            """)

            st.session_state.tryple_time = st.radio(
                "⏱️ How long did you incubate with TrypLE?",
                ["3 min", "6–7 min ✅", "10 min"],
                index=["3 min","6–7 min ✅","10 min"].index(st.session_state.tryple_time),
                help="TrypLE timing is critical - too short = clumps, too long = cell damage"
            )

            if "6–7 min" in st.session_state.tryple_time:
                st.success("✅ Optimal timing! Cells should be nicely dissociated.")
            elif "3 min" in st.session_state.tryple_time:
                st.warning("⚠️ Might be too short - check for cell clumps. May affect viability.")
            else:
                st.error("⚠️ Too long! Extended TrypLE exposure can damage iPSCs.")

            st.markdown("---")

            st.session_state.centrifuge_ok = st.radio(
                "🔄 Centrifuge settings used:",
                ["Yes (300 g, 5 min) ✅", "No (wrong speed/time)"],
                index=["Yes (300 g, 5 min) ✅","No (wrong speed/time)"].index(st.session_state.centrifuge_ok),
                help="Gentle centrifugation prevents cell damage"
            )

            if "Yes" in st.session_state.centrifuge_ok:
                st.success("✅ Correct settings for iPSCs")
            else:
                st.error("⚠️ Wrong settings may cause cell loss or damage!")

        with col2:
            st.info("""
            **💡 Pro Tips:**
            - Pre-warm all media to 37°C
            - Don't over-dissociate - single cells are stressed
            - Keep cells at RT for minimal time
            - Use swing-bucket rotor, not fixed angle
            """)

            st.warning("""
            **⚠️ Common Mistakes:**
            - Forgetting to neutralize TrypLE
            - Too high centrifuge speed (>500g)
            - Letting cells sit at room temp >10 min
            """)

        col3, col4 = st.columns(2)
        with col3:
            if st.button("⬅️ Back to Pre-check", use_container_width=True):
                st.session_state.delivery_step = 0
                st.rerun()
        with col4:
            if st.button("✅ Proceed to Pellet Handling", use_container_width=True, type="primary"):
                st.session_state.delivery_step = 2
                add_lab_note(f"T+15: Cells harvested. TrypLE: {st.session_state.tryple_time}, Centrifuge: {st.session_state.centrifuge_ok}")
                st.rerun()

    # STEP 3: Pellet Handling
    elif st.session_state.delivery_step == 2 and not st.session_state.delivery_locked:
        st.markdown("### 3️⃣ Pellet Handling & Resuspension")

        col1, col2 = st.columns([1.3, 1])

        with col1:
            st.markdown("**🔍 Critical Step: Inspect the pellet**")

            st.session_state.pellet_found = st.radio(
                "Do you see a cell pellet at the bottom of the tube?",
                ["Yes ✅", "No"],
                index=["Yes ✅","No"].index(st.session_state.pellet_found),
                help="Pellet should be ~1-2mm diameter, beige/white color"
            )

            if "Yes" in st.session_state.pellet_found:
                st.success("✅ Great! You can see the pellet. Handle carefully - it's loose!")
            else:
                st.error("❌ **STOP!** No pellet means cells were lost. Check centrifuge settings and tube integrity. This run may fail.")

            st.markdown("---")

            st.session_state.aspirate_tool = st.radio(
                "Tool for removing supernatant:",
                ["Pasteur pipette ✅", "Serological pipette"],
                index=["Pasteur pipette ✅","Serological pipette"].index(st.session_state.aspirate_tool),
                help="Gentleness matters - don't disturb the pellet!"
            )

            if "Pasteur" in st.session_state.aspirate_tool:
                st.success("✅ Good choice - gentle aspiration minimizes pellet disturbance")
            else:
                st.warning("⚠️ Serological pipettes can create strong vacuum - risk of losing pellet!")

            st.markdown("---")

            st.session_state.buffer_choice = st.radio(
                "Resuspension buffer:",
                ["R buffer ✅", "PBS"],
                index=["R buffer ✅","PBS"].index(st.session_state.buffer_choice),
                help="Buffer chemistry matters for electroporation!"
            )

            if "R buffer" in st.session_state.buffer_choice:
                st.success("✅ Correct! Neon R buffer is optimized for electroporation (low salt, no phenol red)")
            else:
                st.error("❌ PBS has wrong ionic strength for electroporation! Will cause cell death and arcing.")

        with col2:
            # Show pellet visualization
            fig = show_pellet_view(st.session_state.pellet_found)
            st.pyplot(fig, clear_figure=True)

            st.info("""
            **🎯 Best Practices:**
            - Tilt tube at 45° when aspirating
            - Leave ~50µL above pellet, then remove
            - Don't pipette directly onto pellet
            - Resuspend gently - no vortexing!
            """)

        col3, col4 = st.columns(2)
        with col3:
            if st.button("⬅️ Back to Harvesting", use_container_width=True):
                st.session_state.delivery_step = 1
                st.rerun()
        with col4:
            if st.button("✅ Proceed to RNP Assembly", use_container_width=True, type="primary"):
                st.session_state.delivery_step = 3
                add_lab_note(f"T+25: Pellet handling. Pellet: {st.session_state.pellet_found}, Tool: {st.session_state.aspirate_tool}, Buffer: {st.session_state.buffer_choice}")
                st.rerun()

    # STEP 4: RNP Complex Assembly
    elif st.session_state.delivery_step == 3 and not st.session_state.delivery_locked:
        st.markdown("### 4️⃣ RNP Complex Assembly")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("""
            **⚗️ Preparing the RNP Complex**

            The RNP (Ribonucleoprotein) complex consists of:
            - **Cas9 protein** (enzyme that cuts DNA)
            - **sgRNA** (guide that finds target sequence)

            These must be mixed in the correct ratio and given time to complex.
            """)

            st.session_state.rna_cas_ratio = st.slider(
                "sgRNA : Cas9 molar ratio",
                0.5, 2.0,
                float(st.session_state.rna_cas_ratio),
                0.1,
                help="Optimal ratio ensures all Cas9 is bound to guide RNA"
            )

            if 1.0 <= st.session_state.rna_cas_ratio <= 1.5:
                st.success(f"✅ Ratio {st.session_state.rna_cas_ratio:.1f}:1 is optimal! Slight excess sgRNA ensures full Cas9 loading.")
            elif st.session_state.rna_cas_ratio < 1.0:
                st.warning(f"⚠️ Ratio {st.session_state.rna_cas_ratio:.1f}:1 means excess Cas9 - some will be unguided (non-specific cutting risk)")
            else:
                st.warning(f"⚠️ Ratio {st.session_state.rna_cas_ratio:.1f}:1 is very high - wasteful and may affect complex stability")

            st.markdown("---")

            st.info("""
            **⏱️ Complexing Time:**
            - Mix Cas9 + sgRNA in PCR tube
            - Incubate 10-15 min at room temperature
            - Do NOT heat or freeze
            - Use within 1 hour of complexing
            """)

        with col2:
            st.markdown("""
            **🧮 Your RNP Recipe**
            *(for 1 million cells)*
            """)

            # Calculate amounts based on ratio
            cas9_ug = 3.0
            sgrna_ug = cas9_ug * float(st.session_state.rna_cas_ratio) * (160/66)  # MW correction

            st.code(f"""
Cas9 protein:  {cas9_ug:.1f} µg
sgRNA:         {sgrna_ug:.1f} µg
R buffer:      to 10 µL total

→ Mix and incubate 15 min at RT
→ Proceed immediately after cell prep
            """, language="text")

            st.warning("""
            **⚠️ Sterile Technique:**
            - Work in hood
            - Use filter tips
            - Keep reagents on ice
            - Avoid freeze-thaw cycles
            """)

        col3, col4 = st.columns(2)
        with col3:
            if st.button("⬅️ Back to Pellet Handling", use_container_width=True):
                st.session_state.delivery_step = 2
                st.rerun()
        with col4:
            if st.button("✅ Proceed to Electroporation", use_container_width=True, type="primary"):
                st.session_state.delivery_step = 4
                add_lab_note(f"T+40: RNP assembled. sgRNA:Cas9 ratio = {st.session_state.rna_cas_ratio:.1f}:1")
                st.rerun()

    # STEP 5: Electroporation Setup
    elif st.session_state.delivery_step == 4 and not st.session_state.delivery_locked:
        st.markdown("### 5️⃣ Electroporation Setup - Neon System")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("**⚡ Setting up the Neon Transfection System**")

            st.session_state.buffer_e_added = st.radio(
                "Did you add 3mL Buffer E to the Neon tube?",
                ["Yes ✅", "No"],
                index=["Yes ✅","No"].index(st.session_state.buffer_e_added),
                help="Buffer E is the electrolytic buffer - REQUIRED for conductivity"
            )

            if "Yes" in st.session_state.buffer_e_added:
                st.success("✅ Good! Buffer E provides the conductive path for the electrical pulse.")
            else:
                st.error("❌ **CRITICAL ERROR:** Without Buffer E, the system won't work! No pulse will be delivered.")

            st.markdown("---")

            st.markdown("**Loading the Neon tip:**")
            st.markdown("""
            1. Mix cells + RNP complex (10 µL total)
            2. Draw up into Neon tip (watch for bubbles!)
            3. Insert tip into station
            """)

            st.session_state.bubbles = st.radio(
                "Do you see bubbles in the Neon tip?",
                ["No ✅", "Yes"],
                index=["No ✅","Yes"].index(st.session_state.bubbles),
                help="Bubbles cause arcing and kill cells!"
            )

            if "No" in st.session_state.bubbles:
                st.success("✅ Perfect! Clean tip loading = successful electroporation")
            else:
                st.error("⚠️ **BUBBLES DETECTED!** This will cause electrical arcing. Reload the tip carefully.")

            st.markdown("---")

            st.session_state.neon_program = st.radio(
                "Electroporation program:",
                ["1200 V • 30 ms • 1 pulse ✅", "Custom (too harsh)", "Custom (too mild)"],
                index=["1200 V • 30 ms • 1 pulse ✅","Custom (too harsh)","Custom (too mild)"].index(st.session_state.neon_program),
                help="iPSCs are sensitive - program must be optimized"
            )

            if "1200 V" in st.session_state.neon_program:
                st.success("✅ Validated program for iPSCs - balances delivery and viability")
            elif "harsh" in st.session_state.neon_program:
                st.error("⚠️ Too harsh! High voltage/long pulse kills iPSCs. Expect <30% viability.")
            else:
                st.warning("⚠️ Too mild - cells survive but RNP won't enter. Low editing efficiency.")

        with col2:
            # Show electroporation visualization
            fig = show_electroporation_animation(st.session_state.bubbles, st.session_state.neon_program)
            st.pyplot(fig, clear_figure=True)

            st.info("""
            **🎯 Neon Tips:**
            - Use 10µL tips (gold band)
            - Load slowly to avoid bubbles
            - Insert tip fully into station
            - Pulse immediately after loading
            - Don't reuse tips
            """)

            st.warning("""
            **⚡ What happens during pulse:**
            - Electric field permeabilizes membrane
            - RNP enters through pores
            - Cells recover in minutes
            - 60-80% typically survive
            """)

        col3, col4 = st.columns(2)
        with col3:
            if st.button("⬅️ Back to RNP Assembly", use_container_width=True):
                st.session_state.delivery_step = 3
                st.rerun()
        with col4:
            if st.button("⚡ PULSE & Recover Cells", use_container_width=True, type="primary"):
                st.session_state.delivery_step = 5
                add_lab_note(f"T+55: Electroporation performed. Program: {st.session_state.neon_program}, Buffer E: {st.session_state.buffer_e_added}, Bubbles: {st.session_state.bubbles}")
                st.rerun()

    # STEP 6: Recovery
    elif st.session_state.delivery_step == 5 and not st.session_state.delivery_locked:
        st.markdown("### 6️⃣ Pulse Complete - Cell Recovery")

        st.success("⚡ **Pulse delivered!** Cells have been electroporated.")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("**🧫 Immediate Post-Pulse Recovery**")

            st.markdown("""
            **Critical next 2 hours:**
            - Cells are stressed and fragile
            - Need optimal recovery conditions
            - CloneR (ROCK inhibitor) prevents anoikis
            - Gentle handling is essential
            """)

            st.session_state.recovery_media = st.radio(
                "Recovery medium used:",
                ["StemFlex + CloneR ✅", "StemFlex (no CloneR)"],
                index=["StemFlex + CloneR ✅","StemFlex (no CloneR)"].index(st.session_state.recovery_media),
                help="CloneR dramatically improves survival of electroporated iPSCs"
            )

            if "CloneR" in st.session_state.recovery_media:
                st.success("✅ Excellent! CloneR (ROCK inhibitor) prevents single-cell death. Expect 2-3x better survival.")
            else:
                st.warning("⚠️ No CloneR = high death rate. iPSCs are very sensitive to dissociation stress.")

            st.markdown("---")

            st.session_state.coating = st.radio(
                "Plate coating:",
                ["Geltrex (pre-coated) ✅", "Matrigel", "Uncoated"],
                index=["Geltrex (pre-coated) ✅","Matrigel","Uncoated"].index(st.session_state.coating),
                help="iPSCs require ECM coating for attachment"
            )

            if "Geltrex" in st.session_state.coating:
                st.success("✅ Geltrex (reduced growth factor) is ideal for iPSC maintenance")
            elif "Matrigel" in st.session_state.coating:
                st.info("✓ Matrigel works but variable lot-to-lot. Geltrex is more consistent.")
            else:
                st.error("❌ Uncoated plates = cells won't attach! Total failure expected.")

            st.markdown("---")

            st.session_state.density = st.radio(
                "Plating density:",
                ["Optimal ✅", "Too sparse", "Too dense"],
                index=["Optimal ✅","Too sparse","Too dense"].index(st.session_state.density),
                help="Density affects recovery and colony formation"
            )

            if "Optimal" in st.session_state.density:
                st.success("✅ Good density - cells have space but benefit from paracrine support")
            elif "sparse" in st.session_state.density:
                st.warning("⚠️ Too sparse - cells lack paracrine support. Lower survival expected.")
            else:
                st.warning("⚠️ Too dense - overcrowding and competition. Suboptimal recovery.")

        with col2:
            # Show recovery plate
            fig = show_recovery_plate(st.session_state.density, st.session_state.coating)
            st.pyplot(fig, clear_figure=True)

            st.info("""
            **📅 Recovery Timeline:**

            **Day 0 (today):** Electroporation
            - Keep cells undisturbed 24h

            **Day 1:** First media change
            - Remove CloneR
            - Check for attachment

            **Day 2-3:** Recovery phase
            - Daily media changes
            - Monitor viability

            **Day 4-7:** Expansion
            - Colonies should grow
            - Prepare for genotyping
            """)

        st.markdown("---")

        # Final summary
        viability, delivery_eff, stress = delivery_scores()
        st.markdown("### 📊 Predicted Outcomes")

        c1, c2, c3 = st.columns(3)
        c1.metric("Expected Viability", f"{viability}%",
                 delta="Excellent" if viability >= 75 else ("Moderate" if viability >= 50 else "Poor"),
                 delta_color="normal")
        c2.metric("Expected Editing", f"{delivery_eff}%",
                 delta="Strong" if delivery_eff >= 65 else ("Moderate" if delivery_eff >= 45 else "Weak"),
                 delta_color="normal")
        c3.metric("Cell Stress Score", f"{stress}%",
                 delta="Low" if stress <= 20 else ("Moderate" if stress <= 40 else "High"),
                 delta_color="inverse")

        # Lab notebook summary
        with st.expander("📓 View Lab Notebook Entries", expanded=True):
            for note in st.session_state.protocol_notes:
                st.text(note)
            st.text(f"T+70: Recovery plating. Media: {st.session_state.recovery_media}, Coating: {st.session_state.coating}, Density: {st.session_state.density}")
            st.text("T+90: Protocol complete. Plate in incubator (37°C, 5% CO2). First check: 24h.")

        st.markdown("---")

        col3, col4 = st.columns(2)
        with col3:
            if st.button("⬅️ Back to Electroporation", use_container_width=True):
                st.session_state.delivery_step = 4
                st.rerun()
        with col4:
            if st.button("🔒 Lock Delivery & Move to Incubator", use_container_width=True, type="primary"):
                st.session_state.delivery_locked = True
                add_lab_note(f"Protocol locked. Expected viability: {viability}%, Expected editing: {delivery_eff}%")
                st.success("✅ Protocol complete! Cells are in the incubator. Continue to **Bulk Analysis** (Day 7+)")
                st.balloons()
                st.rerun()

    # If already locked, show summary
    else:
        st.success("✅ Delivery protocol is complete and locked.")
        st.info("Your electroporated cells are growing in the incubator. After 7-10 days of expansion, you'll harvest cells for bulk edit analysis. Continue to **Bulk Analysis** tab.")

        # Show final summary
        viability, delivery_eff, stress = delivery_scores()
        st.markdown("### 📊 Final Protocol Summary")

        c1, c2, c3 = st.columns(3)
        c1.metric("Viability", f"{viability}%")
        c2.metric("Editing Efficiency", f"{delivery_eff}%")
        c3.metric("Stress Score", f"{stress}%")

        with st.expander("📓 Complete Lab Notebook"):
            for note in st.session_state.protocol_notes:
                st.text(note)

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
