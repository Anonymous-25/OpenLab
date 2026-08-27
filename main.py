# ================================================================
# OpenLab - Ketcher.py
# Single-file Streamlit Chemistry / Molecular Analysis Workbench
#
# Features
#   • Ketcher 2D molecule editor
#   • Multi-format molecule import
#   • Ligand PDB -> editable Ketcher molecule
#   • Separate protein PDB workspace
#   • Mol* 3D visualization
#   • User-controlled conformer generation
#   • Optional geometry optimization
#   • RDKit analysis
#   • Drug-likeness
#   • PAINS
#   • Graph laboratory
#   • Conformer laboratory
#   • Optional PySCF DFT
#   • Optional OpenMM
#   • Batch SDF/SMILES analysis
#   • Export center
#
# Removed intentionally:
#   • AutoDock Vina
#   • Meeko
#   • DeepChem
# ================================================================

import os
import io
import re
import json
import math
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import (
    AllChem,
    Descriptors,
    Lipinski,
    QED,
    rdMolDescriptors,
    FilterCatalog,
    Crippen,
)

from streamlit_ketcher import st_ketcher

try:
    from streamlit_molstar import st_molstar
    MOLSTAR_AVAILABLE = True
except ImportError:
    MOLSTAR_AVAILABLE = False


# ================================================================
# OPTIONAL PYSCF
# ================================================================

try:
    from pyscf import gto, dft
    PYSCF_AVAILABLE = True
except ImportError:
    PYSCF_AVAILABLE = False


# ================================================================
# OPTIONAL OPENMM
# ================================================================

try:
    import openmm
    import openmm.app as openmm_app
    import openmm.unit as openmm_unit

    OPENMM_AVAILABLE = True
except ImportError:
    OPENMM_AVAILABLE = False


# ================================================================
# PAGE
# ================================================================

st.set_page_config(
    page_title="OpenLab • Molecular Discovery Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/yourusername/OpenLab",
        "Report a Bug": "https://github.com/yourusername/OpenLab/issues",
        "About": """
        OpenLab

        Integrated Molecular Informatics Platform

        Features:
        • Ketcher 2D Chemical Editor
        • RDKit Descriptor Engine
        • Mol* 3D Structure Viewer
        • PySCF Quantum Chemistry
        • OpenMM Molecular Dynamics
        • Protein & Ligand Visualization
        • Conformer Generation
        • ADME & Drug-Likeness Analysis
        • Batch SDF Screening
        • Scientific Data Export
        """
    }
)
st.logo("https://github.com/Anonymous-25/OpenLab/blob/main/image.png?raw=true",size="large")

# ================================================================
# CSS
# ================================================================

st.markdown(
    """
    <style>
    .openlab-card {
        padding: 1rem;
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 14px;
        margin-bottom: 1rem;
    }

    .openlab-small {
        font-size: .85rem;
        opacity: .75;
    }

    .status-ok {
        padding: .35rem .65rem;
        border-radius: 999px;
        background: rgba(40,180,90,.12);
        border: 1px solid rgba(40,180,90,.30);
    }

    .status-warn {
        padding: .35rem .65rem;
        border-radius: 999px;
        background: rgba(240,180,40,.12);
        border: 1px solid rgba(240,180,40,.30);
    }

    iframe.stCustomComponentV1 {
        border-radius: 14px !important;
    }

    [data-testid="stMetric"] {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ================================================================
# SESSION STATE
# ================================================================

DEFAULT_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"

DEFAULTS = {
    "active_smiles": DEFAULT_SMILES,
    "molecule_source": "Default molecule",
    "molecule_revision": 0,

    "mol": None,
    "mol_3d": None,
    "conformer_ids": [],
    "selected_conformer": 0,

    "last_generated_smiles": None,
    "last_ketcher_smiles": None,

    "protein_bytes": None,
    "protein_name": None,
    "protein_text": None,

    "optimization_results": {},
    "quantum_results": None,
    "md_results": None,

    "import_message": None,
    "import_error": None,

    "ketcher_dark": False,
    "molstar_dark": True,

    "batch_results": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ================================================================
# HELPERS
# ================================================================

def safe_key(text):
    """Create a Streamlit-safe stable key."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(text))


def set_active_molecule(
    mol,
    source="Unknown",
    smiles=None,
    clear_3d=True,
):
    """
    Make a molecule the single active molecule in the application.
    """

    if mol is None:
        raise ValueError("Cannot activate an empty molecule.")

    mol = Chem.Mol(mol)

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(
            f"RDKit could not sanitize the molecule: {exc}"
        )

    if smiles is None:
        smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

    st.session_state.mol = mol
    st.session_state.active_smiles = smiles
    st.session_state.molecule_source = source
    st.session_state.molecule_revision += 1

    if clear_3d:
        st.session_state.mol_3d = None
        st.session_state.conformer_ids = []
        st.session_state.selected_conformer = 0
        st.session_state.optimization_results = {}

    st.session_state.last_ketcher_smiles = smiles


def parse_molecule_from_text(text, extension=""):
    """
    Try multiple RDKit parsers.

    Returns:
        RDKit Mol
    """

    if text is None:
        return None

    text = text.strip()

    if not text:
        return None

    ext = extension.lower().lstrip(".")

    # ------------------------------------------------------------
    # SMILES
    # ------------------------------------------------------------

    if ext in {"smi", "smiles", "txt"}:
        first_line = text.splitlines()[0].strip()

        mol = Chem.MolFromSmiles(first_line)

        if mol is not None:
            return mol

    # ------------------------------------------------------------
    # MOL / SDF
    # ------------------------------------------------------------

    if ext in {"mol", "sdf"}:
        mol = Chem.MolFromMolBlock(
            text,
            sanitize=False,
            removeHs=False,
        )

        if mol is not None:
            Chem.SanitizeMol(mol)
            return mol

    # ------------------------------------------------------------
    # MOL2
    # ------------------------------------------------------------

    if ext == "mol2":
        # RDKit supports Mol2 in many builds.
        try:
            mol = Chem.MolFromMol2Block(
                text,
                sanitize=False,
                removeHs=False,
            )

            if mol is not None:
                Chem.SanitizeMol(mol)
                return mol
        except Exception:
            pass

    # ------------------------------------------------------------
    # PDB
    # ------------------------------------------------------------

    if ext == "pdb":
        mol = Chem.MolFromPDBBlock(
            text,
            sanitize=False,
            removeHs=False,
        )

        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
                return mol
            except Exception:
                pass

        # Try PDB with sanitization enabled.
        mol = Chem.MolFromPDBBlock(
            text,
            sanitize=True,
            removeHs=False,
        )

        if mol is not None:
            return mol

    # ------------------------------------------------------------
    # Generic fallbacks
    # ------------------------------------------------------------

    # Try SMILES
    mol = Chem.MolFromSmiles(text)

    if mol is not None:
        return mol

    # Try MolBlock
    try:
        mol = Chem.MolFromMolBlock(
            text,
            sanitize=False,
            removeHs=False,
        )

        if mol is not None:
            Chem.SanitizeMol(mol)
            return mol
    except Exception:
        pass

    # Try PDB
    try:
        mol = Chem.MolFromPDBBlock(
            text,
            sanitize=False,
            removeHs=False,
        )

        if mol is not None:
            Chem.SanitizeMol(mol)
            return mol
    except Exception:
        pass

    return None


def parse_sdf_bytes(data):
    """Read every valid molecule from an SDF byte stream."""

    with tempfile.NamedTemporaryFile(
        suffix=".sdf",
        delete=False,
    ) as tmp:
        tmp.write(data)
        path = tmp.name

    molecules = []

    try:
        supplier = Chem.SDMolSupplier(
            path,
            removeHs=False,
            sanitize=True,
        )

        for mol in supplier:
            if mol is not None:
                molecules.append(mol)

    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    return molecules


def molecule_from_uploaded_file(uploaded):
    """
    Convert an uploaded molecule file into an RDKit molecule.

    SDF returns the first valid molecule.
    """

    if uploaded is None:
        return None, None

    name = uploaded.name
    ext = Path(name).suffix.lower().lstrip(".")

    data = uploaded.getvalue()

    if ext == "sdf":
        molecules = parse_sdf_bytes(data)

        if not molecules:
            raise ValueError(
                "No valid molecule was found in the SDF file."
            )

        return molecules[0], name

    try:
        text = data.decode(
            "utf-8",
            errors="replace",
        )
    except Exception:
        text = str(data)

    mol = parse_molecule_from_text(
        text,
        ext,
    )

    if mol is None:
        raise ValueError(
            f"Could not parse '{name}' as a molecule."
        )

    return mol, name


def molecule_to_smiles(mol):
    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )


def mol_to_molblock(mol, conf_id=-1):
    if mol.GetNumConformers() > 0:
        return Chem.MolToMolBlock(
            mol,
            confId=int(conf_id),
        )

    return Chem.MolToMolBlock(mol)


def mol_to_sdf(mol, conf_id=-1):
    block = mol_to_molblock(mol, conf_id)

    return (
        block.rstrip()
        + "\n$$$$\n"
    )


def mol_to_xyz(mol, conf_id=-1):
    mol_xyz = Chem.AddHs(Chem.Mol(mol))

    if mol_xyz.GetNumConformers() == 0:
        status = AllChem.EmbedMolecule(
            mol_xyz,
            randomSeed=42,
        )

        if status != 0:
            raise RuntimeError(
                "Could not generate coordinates for XYZ export."
            )

    conf = mol_xyz.GetConformer()

    lines = [
        str(mol_xyz.GetNumAtoms()),
        "OpenLab XYZ export",
    ]

    for atom in mol_xyz.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())

        lines.append(
            f"{atom.GetSymbol()} "
            f"{p.x:.6f} "
            f"{p.y:.6f} "
            f"{p.z:.6f}"
        )

    return "\n".join(lines) + "\n"


def molecule_to_pdb(mol, conf_id=0):
    if mol.GetNumConformers() == 0:
        raise ValueError(
            "Molecule does not have 3D coordinates."
        )

    return Chem.MolToPDBBlock(
        mol,
        confId=int(conf_id),
    )


def remove_pdb_end(text):
    lines = []

    for line in text.splitlines():
        if line.strip() == "END":
            continue

        lines.append(line)

    return "\n".join(lines)


def combine_protein_ligand(
    protein_text,
    ligand_text,
):
    protein = remove_pdb_end(protein_text)
    ligand = remove_pdb_end(ligand_text)

    return (
        protein.rstrip()
        + "\n"
        + ligand.rstrip()
        + "\nEND\n"
    )


def temp_structure_file(text, suffix=".pdb"):
    fd, path = tempfile.mkstemp(
        suffix=suffix,
    )

    with os.fdopen(
        fd,
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(text)

    return path


# ================================================================
# 3D GENERATION
# ================================================================

def generate_3d(
    mol,
    count,
    seed,
    use_random_coords=False,
    use_basic_knowledge=True,
    enforce_chirality=True,
    use_small_ring_torsions=True,
    use_macrocycle_torsions=True,
    prune_rms=0.5,
    max_attempts=0,
):
    work = Chem.AddHs(
        Chem.Mol(mol)
    )

    params = AllChem.ETKDGv3()

    params.randomSeed = int(seed)

    params.useRandomCoords = bool(
        use_random_coords
    )

    params.useBasicKnowledge = bool(
        use_basic_knowledge
    )

    params.enforceChirality = bool(
        enforce_chirality
    )

    params.useSmallRingTorsions = bool(
        use_small_ring_torsions
    )

    params.useMacrocycleTorsions = bool(
        use_macrocycle_torsions
    )

    params.pruneRmsThresh = float(
        prune_rms
    )

    if max_attempts > 0:
        params.maxAttempts = int(
            max_attempts
        )

    cids = AllChem.EmbedMultipleConfs(
        work,
        numConfs=int(count),
        params=params,
    )

    return work, list(cids)


# ================================================================
# FORCE FIELD
# ================================================================

def get_force_field(
    mol,
    conf_id,
    force_field,
):
    if force_field == "MMFF94":
        props = AllChem.MMFFGetMoleculeProperties(
            mol,
            mmffVariant="MMFF94",
        )

        if props is None:
            return None

        return AllChem.MMFFGetMoleculeForceField(
            mol,
            props,
            confId=int(conf_id),
        )

    if force_field == "MMFF94s":
        props = AllChem.MMFFGetMoleculeProperties(
            mol,
            mmffVariant="MMFF94s",
        )

        if props is None:
            return None

        return AllChem.MMFFGetMoleculeForceField(
            mol,
            props,
            confId=int(conf_id),
        )

    if force_field == "UFF":
        return AllChem.UFFGetMoleculeForceField(
            mol,
            confId=int(conf_id),
        )

    return None


def optimize_conformer(
    mol,
    conf_id,
    force_field,
    max_iters,
):
    try:
        if force_field == "MMFF94":
            result = AllChem.MMFFOptimizeMolecule(
                mol,
                confId=int(conf_id),
                maxIters=int(max_iters),
                mmffVariant="MMFF94",
            )

        elif force_field == "MMFF94s":
            result = AllChem.MMFFOptimizeMolecule(
                mol,
                confId=int(conf_id),
                maxIters=int(max_iters),
                mmffVariant="MMFF94s",
            )

        elif force_field == "UFF":
            result = AllChem.UFFOptimizeMolecule(
                mol,
                confId=int(conf_id),
                maxIters=int(max_iters),
            )

        else:
            return {
                "status": "failed",
                "code": -1,
                "message": "Unsupported force field.",
            }

        if result == 0:
            return {
                "status": "converged",
                "code": 0,
                "message": "Geometry optimization converged.",
            }

        return {
            "status": "not_converged",
            "code": int(result),
            "message": (
                "Optimization did not fully converge "
                f"within {max_iters} iterations. "
                "The resulting geometry is still available."
            ),
        }

    except Exception as exc:
        return {
            "status": "failed",
            "code": -1,
            "message": str(exc),
        }


def calculate_conformer_energy(
    mol,
    conf_id,
    force_field,
):
    try:
        ff = get_force_field(
            mol,
            conf_id,
            force_field,
        )

        if ff is None:
            return None

        return float(
            ff.CalcEnergy()
        )

    except Exception:
        return None


def optimize_all_conformers(
    mol,
    force_field,
    max_iters,
):
    results = {}

    for cid in range(
        mol.GetNumConformers()
    ):
        results[cid] = optimize_conformer(
            mol,
            cid,
            force_field,
            max_iters,
        )

    return results


# ================================================================
# ESOL
# ================================================================

def predict_esol(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    rot = Lipinski.NumRotatableBonds(mol)

    heavy = mol.GetNumHeavyAtoms()

    aromatic = sum(
        atom.GetIsAromatic()
        for atom in mol.GetAtoms()
    )

    aromatic_prop = (
        aromatic / heavy
        if heavy
        else 0
    )

    return (
        0.16
        - 1.5
        - (
            0.01
            * (mw - 40)
        )
        - (
            0.066
            * logp
        )
        + (
            0.066
            * aromatic_prop
        )
    )


# ================================================================
# PAINS
# ================================================================

@st.cache_resource
def load_pains():
    params = FilterCatalog.FilterCatalogParams()

    params.AddCatalog(
        FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS
    )

    return FilterCatalog.FilterCatalog(
        params
    )


PAINS = load_pains()


# ================================================================
# PYSCF
# ================================================================

def run_pyscf(
    mol,
    basis="6-31g",
    functional="b3lyp",
    charge=0,
    spin=0,
    max_cycle=50,
    conv_tol=1e-9,
):
    if not PYSCF_AVAILABLE:
        raise ImportError(
            "PySCF is not installed."
        )

    work = Chem.AddHs(
        Chem.Mol(mol)
    )

    if work.GetNumConformers() == 0:
        status = AllChem.EmbedMolecule(
            work,
            randomSeed=42,
        )

        if status != 0:
            raise RuntimeError(
                "Could not generate coordinates."
            )

        AllChem.MMFFOptimizeMolecule(work)

    conf = work.GetConformer()

    atom_lines = []

    for atom in work.GetAtoms():
        p = conf.GetAtomPosition(
            atom.GetIdx()
        )

        atom_lines.append(
            (
                f"{atom.GetSymbol()} "
                f"{p.x:.8f} "
                f"{p.y:.8f} "
                f"{p.z:.8f}"
            )
        )

    pyscf_mol = gto.M(
        atom="; ".join(atom_lines),
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )

    mf = dft.RKS(
        pyscf_mol
    )

    mf.xc = functional

    mf.max_cycle = int(
        max_cycle
    )

    mf.conv_tol = float(
        conv_tol
    )

    energy = mf.kernel()

    if not mf.converged:
        convergence_status = "Not converged"
    else:
        convergence_status = "Converged"

    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ

    occupied = np.where(
        mo_occ > 0
    )[0]

    if len(occupied) == 0:
        raise RuntimeError(
            "Could not determine HOMO."
        )

    homo_idx = int(
        occupied[-1]
    )

    lumo_idx = homo_idx + 1

    if lumo_idx >= len(
        mo_energy
    ):
        raise RuntimeError(
            "Could not determine LUMO."
        )

    factor = 27.211386245988

    homo = float(
        mo_energy[homo_idx]
        * factor
    )

    lumo = float(
        mo_energy[lumo_idx]
        * factor
    )

    charges = None

    try:
        mulliken = mf.mulliken_pop(
            verbose=0
        )

        if isinstance(
            mulliken,
            tuple,
        ):
            charges = mulliken[0]
    except Exception:
        charges = None

    return {
        "scf_energy_hartree": float(
            energy
        ),
        "homo_ev": homo,
        "lumo_ev": lumo,
        "gap_ev": lumo - homo,
        "convergence": convergence_status,
        "mo_energies_ev": (
            np.asarray(
                mo_energy
            )
            * factor
        ).tolist(),
        "charges": (
            np.asarray(
                charges
            ).tolist()
            if charges is not None
            else None
        ),
    }


# ================================================================
# OPENMM
# ================================================================

def run_openmm(
    pdb_bytes,
    steps,
    temperature,
    timestep_fs,
    friction_per_ps,
    minimize,
    nonbonded,
):
    if not OPENMM_AVAILABLE:
        raise ImportError(
            "OpenMM is not installed."
        )

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(
            tmp,
            "input.pdb",
        )

        with open(
            path,
            "wb",
        ) as handle:
            handle.write(
                pdb_bytes
            )

        pdb = openmm_app.PDBFile(
            path
        )

        forcefield = (
            openmm_app.ForceField(
                "amber14-all.xml",
                "amber14/tip3pfb.xml",
            )
        )

        if nonbonded == "NoCutoff":
            method = openmm_app.NoCutoff

        elif nonbonded == "CutoffNonPeriodic":
            method = openmm_app.CutoffNonPeriodic

        else:
            method = openmm_app.CutoffPeriodic

        system = forcefield.createSystem(
            pdb.topology,
            nonbondedMethod=method,
        )

        integrator = (
            openmm.LangevinMiddleIntegrator(
                float(temperature)
                * openmm_unit.kelvin,
                float(friction_per_ps)
                / openmm_unit.picosecond,
                float(timestep_fs)
                * openmm_unit.femtoseconds,
            )
        )

        simulation = openmm_app.Simulation(
            pdb.topology,
            system,
            integrator,
        )

        simulation.context.setPositions(
            pdb.positions
        )

        if minimize:
            simulation.minimizeEnergy()

        if int(steps) > 0:
            simulation.step(
                int(steps)
            )

        state = (
            simulation
            .context
            .getState(
                getEnergy=True,
                getPositions=True,
            )
        )

        energy = (
            state
            .getPotentialEnergy()
            .value_in_unit(
                openmm_unit.kilojoules_per_mole
            )
        )

        return {
            "potential_energy_kj_mol": float(
                energy
            ),
            "positions": state.getPositions(),
        }


# ================================================================
# PROPERTY TABLE
# ================================================================

def property_dataframe(mol):
    formula = rdMolDescriptors.CalcMolFormula(
        mol
    )

    return pd.DataFrame(
        {
            "Property": [
                "Formula",
                "Molecular Weight",
                "Exact Mass",
                "LogP",
                "TPSA",
                "H-Bond Donors",
                "H-Bond Acceptors",
                "Rotatable Bonds",
                "Heavy Atoms",
                "Fraction Csp3",
                "Formal Charge",
                "Ring Count",
                "Aromatic Rings",
                "Aliphatic Rings",
                "QED",
                "ESOL LogS",
            ],
            "Value": [
                formula,
                Descriptors.MolWt(mol),
                Descriptors.ExactMolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol),
                mol.GetNumHeavyAtoms(),
                rdMolDescriptors.CalcFractionCSP3(mol),
                Chem.GetFormalCharge(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcNumAromaticRings(mol),
                rdMolDescriptors.CalcNumAliphaticRings(mol),
                QED.qed(mol),
                predict_esol(mol),
            ],
        }
    )


# ================================================================
# MAIN HEADER
# ================================================================

st.title(":green[:material/genetics: OpenLab]")

st.caption(
    "● Interactive cheminformatics ● molecular visualization ● computational chemistry workspace"
)


# ================================================================
# SIDEBAR — ONLY GLOBAL SETTINGS
# ================================================================

with st.sidebar:

    st.header(":material/settings: Global Settings")

    st.session_state.ketcher_dark = st.toggle(
        "2D Editor Dark Mode",
        value=st.session_state.ketcher_dark,
    )

    st.session_state.molstar_dark = st.toggle(
        "3D viewer Dark Mode",
        value=st.session_state.molstar_dark,
    )

    st.divider()

    st.subheader(":material/deployed_code: 3D Defaults")

    global_force_field = st.selectbox(
        "Default Force Field",
        [
            "MMFF94",
            "MMFF94s",
            "UFF",
        ],
        index=0,
    )

    global_optimize = st.toggle(
        "Optimize Geometry",
        value=True,
    )

    global_opt_iters = st.number_input(
        "Default Optimization Iterations",
        min_value=10,
        max_value=10000,
        value=1000,
        step=100,
    )

    global_seed = st.number_input(
        "Default Random Seed",
        min_value=0,
        max_value=2147483647,
        value=42,
        step=1,
    )

    st.divider()

    st.subheader(":material/manufacturing: Engines")

    engine_df = pd.DataFrame(
        {
            "Engine": [
                "RDKit",
                "Ketcher",
                "Mol*",
                "PySCF",
                "OpenMM",
            ],
            "Status": [
                "Available",
                "Available",
                (
                    "Available"
                    if MOLSTAR_AVAILABLE
                    else "Not installed"
                ),
                (
                    "Available"
                    if PYSCF_AVAILABLE
                    else "Not installed"
                ),
                (
                    "Available"
                    if OPENMM_AVAILABLE
                    else "Not installed"
                ),
            ],
        }
    )

    st.dataframe(
        engine_df,
        hide_index=True,
        use_container_width=True,
    )


# ================================================================
# WORKSPACE TABS
# ================================================================

(
    tab_molecule,
    tab_protein,
    tab_3d,
    tab_analysis,
    tab_graphs,
    tab_conformers,
    tab_quantum,
    tab_md,
    tab_batch,
    tab_export,
) = st.tabs(
    [
        ":material/polymer: Molecule",
        ":material/exercise: Protein",
        ":material/biotech: 3D Workspace",
        ":material/analytics: Analysis",
        ":material/graph_2: Graph Laboratory",
        ":material/cyclone: Conformers",
        ":material/graph_5: Quantum",
        ":material/device_thermostat: OpenMM",
        ":material/lab_research: Batch",
        ":material/publish: Export",
    ]
)


# ================================================================
# MOLECULE WORKSPACE
# ================================================================

with tab_molecule:

    st.header(":orange[:material/polymer: Molecule Workspace]")

    left, right = st.columns(
        [3, 2]
    )

    with right:

        st.subheader(
            ":material/file_upload: Import Molecule"
        )

        uploaded_molecule = st.file_uploader(
            "Molecule file",
            type=[
                "smi",
                "smiles",
                "txt",
                "mol",
                "sdf",
                "mol2",
                "pdb",
            ],
            key="molecule_import",
        )

        if st.button(
            "Import Selected Molecule",
            type="primary",
            use_container_width=True,
        ):

            if uploaded_molecule is None:

                st.warning(
                    "Choose a molecule file first."
                )

            else:

                try:

                    imported_mol, filename = (
                        molecule_from_uploaded_file(
                            uploaded_molecule
                        )
                    )

                    set_active_molecule(
                        imported_mol,
                        source=f"Imported: {filename}",
                    )

                    st.success(
                        f"Imported {filename} successfully."
                    )

                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Import failed: {exc}"
                    )

        st.divider()

        st.subheader(
            ":material/account_balance: Direct Structure Input"
        )

        input_type = st.selectbox(
            "Input type",
            [
                "SMILES",
                "InChI",
            ],
            key="direct_input_type",
        )

        direct_text = st.text_area(
            "Structure",
            height=100,
            placeholder=(
                "Enter SMILES or InChI..."
            ),
            key="direct_structure",
        )

        if st.button(
            "Load Structure",
            use_container_width=True,type="primary"
        ):

            if direct_text.strip():

                try:

                    if input_type == "SMILES":
                        new_mol = Chem.MolFromSmiles(
                            direct_text.strip()
                        )
                    else:
                        new_mol = Chem.MolFromInchi(
                            direct_text.strip()
                        )

                    if new_mol is None:
                        raise ValueError(
                            "Invalid structure."
                        )

                    set_active_molecule(
                        new_mol,
                        source=f"Direct {input_type}",
                    )

                    st.success(
                        "Structure loaded."
                    )

                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Could not load structure: {exc}"
                    )

        st.divider()
        c1, c2 = st.columns(2)

        with c1:

            if st.button(
                "Reset",
                use_container_width=True,
            ):
                mol = Chem.MolFromSmiles(
                    DEFAULT_SMILES
                )

                set_active_molecule(
                    mol,
                    source="Reset",
                )

                st.rerun()

        with c2:

            if st.button(
                "Clear",
                use_container_width=True,
            ):

                st.session_state.mol = None
                st.session_state.active_smiles = ""
                st.session_state.mol_3d = None
                st.session_state.conformer_ids = []

                st.rerun()

    with left:

        st.subheader(
            ":material/edit: Ketcher 2D Editor"
        )

        if st.session_state.mol is None:

            initial_smiles = ""

        else:

            initial_smiles = (
                st.session_state.active_smiles
            )

        # Ketcher dark mode.
        # This is intentionally scoped to the custom component
        # iframe instead of inverting the whole Streamlit page.
        if st.session_state.ketcher_dark:

            st.markdown(
                """
                <style>
                iframe.stCustomComponentV1 {
                    filter: invert(0.92)
                        hue-rotate(180deg);
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

        edited_smiles = st_ketcher(
            value=initial_smiles,
            height=560,
            key=(
                "ketcher_editor_"
                f"{st.session_state.molecule_revision}"
            ),
        )

        if edited_smiles:

            edited_smiles = edited_smiles.strip()

            if (
                edited_smiles
                != st.session_state.active_smiles
            ):

                try:

                    edited_mol = (
                        Chem.MolFromSmiles(
                            edited_smiles
                        )
                    )

                    if edited_mol is not None:

                        # User edited molecule.
                        set_active_molecule(
                            edited_mol,
                            source="Ketcher",
                        )

                        st.rerun()

                except Exception:
                    pass
    if st.session_state.mol is not None:

        mol = st.session_state.mol

        formula = (
            rdMolDescriptors.CalcMolFormula(
                mol
            )
        )

        source = (
            st.session_state.molecule_source
        )

        st.subheader(
            "Active Molecule"
        )

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Atoms",
            mol.GetNumAtoms(),
        )

        c2.metric(
            "Heavy Atoms",
            mol.GetNumHeavyAtoms(),
        )

        c3.metric(
            "Bonds",
            mol.GetNumBonds(),
        )

        c4.metric(
            "Formula",
            formula,
        )

        c5.metric(
            "Source",
            source,
        )

        st.code(
            st.session_state.active_smiles,
            language="text",
        )


# ================================================================
# PROTEIN WORKSPACE
# ================================================================

with tab_protein:

    st.header(":material/exercise: Protein Workspace")

    p_left, p_right = st.columns(
        [2, 3]
    )

    with p_left:

        st.subheader(
            "Protein Import"
        )

        protein_upload = st.file_uploader(
            "Upload Protein PDB",
            type=["pdb", "ent"],
            key="protein_upload",
        )

        if st.button(
            "Load Protein",
            type="primary",
            use_container_width=True,
        ):

            if protein_upload is None:

                st.warning(
                    "Upload a protein PDB first."
                )

            else:

                data = protein_upload.getvalue()

                try:
                    text = data.decode(
                        "utf-8",
                        errors="replace",
                    )

                    atom_records = [
                        line
                        for line in text.splitlines()
                        if line.startswith(
                            (
                                "ATOM",
                                "HETATM",
                            )
                        )
                    ]

                    if not atom_records:
                        st.warning(
                            "The file contains no ATOM/HETATM records."
                        )

                    st.session_state.protein_bytes = data
                    st.session_state.protein_text = text
                    st.session_state.protein_name = (
                        protein_upload.name
                    )

                    st.success(
                        "Protein loaded."
                    )

                except Exception as exc:

                    st.error(
                        f"Protein import failed: {exc}"
                    )

        if st.session_state.protein_bytes:

            st.divider()

            protein_text = (
                st.session_state.protein_text
            )

            atom_records = [
                line
                for line in protein_text.splitlines()
                if line.startswith(
                    (
                        "ATOM",
                        "HETATM",
                    )
                )
            ]

            chains = sorted(
                {
                    line[21].strip()
                    for line in atom_records
                    if len(line) > 21
                }
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Atom Records",
                len(atom_records),
            )

            c2.metric(
                "Chains",
                len(chains),
            )

            st.write(
                "Chains:",
                ", ".join(chains)
                if chains
                else "None",
            )

            if st.button(
                "Remove Protein",
                use_container_width=True,
            ):

                st.session_state.protein_bytes = None
                st.session_state.protein_text = None
                st.session_state.protein_name = None

                st.rerun()

    with p_right:

        st.subheader(
            "Protein Information"
        )

        if not st.session_state.protein_text:

            st.info(
                "No protein is currently loaded."
            )

        else:

            st.success(
                f"Loaded: "
                f"{st.session_state.protein_name}"
            )

            with st.expander(
                "View PDB text"
            ):

                st.code(
                    st.session_state.protein_text,
                    language="text",
                )


# ================================================================
# 3D WORKSPACE
# ================================================================

with tab_3d:

    st.header(":material/biotech: 3D Workspace")

    if st.session_state.mol is None:

        st.info(
            "Load or draw a molecule first."
        )

    else:

        mol = st.session_state.mol

        control_col, viewer_col = st.columns(
            [1, 3]
        )

        with control_col:

            st.subheader(
                "3D Generation"
            )

            conformer_count = st.slider(
                "Conformer count",
                min_value=1,
                max_value=50,
                value=10,
                key="3d_conformer_count",
            )

            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=2147483647,
                value=int(global_seed),
                key="3d_seed",
            )

            prune_rms = st.number_input(
                "Pruning RMS threshold (Å)",
                min_value=0.0,
                max_value=5.0,
                value=0.5,
                step=0.1,
            )

            st.markdown(
                "### ETKDG Controls"
            )

            random_coords = st.checkbox(
                "Use random coordinates",
                value=False,
            )

            basic_knowledge = st.checkbox(
                "Use basic knowledge",
                value=True,
            )

            enforce_chiral = st.checkbox(
                "Enforce chirality",
                value=True,
            )

            small_ring = st.checkbox(
                "Small-ring torsions",
                value=True,
            )

            macrocycle = st.checkbox(
                "Macrocycle torsions",
                value=True,
            )

            max_attempts = st.number_input(
                "Maximum embedding attempts",
                min_value=0,
                max_value=10000,
                value=0,
                step=100,
            )

            st.markdown(
                "### Geometry"
            )

            force_field = st.selectbox(
                "Force field",
                [
                    "MMFF94",
                    "MMFF94s",
                    "UFF",
                ],
                index=[
                    "MMFF94",
                    "MMFF94s",
                    "UFF",
                ].index(
                    global_force_field
                ),
            )

            optimize = st.toggle(
                "Optimize selected conformer",
                value=global_optimize,
            )

            opt_iters = st.number_input(
                "Optimization iterations",
                min_value=10,
                max_value=10000,
                value=int(global_opt_iters),
                step=100,
                disabled=not optimize,
            )

            if st.button(
                ":material/animated_images: Generate 3D",
                type="primary",
                use_container_width=True,
            ):

                try:

                    with st.spinner(
                        "Generating conformers..."
                    ):

                        new_3d, ids = generate_3d(
                            mol,
                            conformer_count,
                            seed,
                            random_coords,
                            basic_knowledge,
                            enforce_chiral,
                            small_ring,
                            macrocycle,
                            prune_rms,
                            max_attempts,
                        )

                    if not ids:

                        st.error(
                            "No conformers could be generated."
                        )

                    else:

                        st.session_state.mol_3d = new_3d
                        st.session_state.conformer_ids = ids
                        st.session_state.selected_conformer = 0
                        st.session_state.optimization_results = {}

                        if optimize:

                            result = optimize_conformer(
                                new_3d,
                                0,
                                force_field,
                                opt_iters,
                            )

                            st.session_state.optimization_results[
                                0
                            ] = result

                        st.success(
                            f"Generated {len(ids)} conformers."
                        )

                except Exception as exc:

                    st.error(
                        f"3D generation failed: {exc}"
                    )

        with viewer_col:

            st.subheader(
                "Mol* Viewer"
            )

            if not MOLSTAR_AVAILABLE:

                st.error(
                    "streamlit-molstar is not installed."
                )

                st.code(
                    "pip install streamlit-molstar"
                )

            elif st.session_state.mol_3d is None:

                st.info(
                    "Generate a 3D structure to display it."
                )

            else:

                mol3d = (
                    st.session_state.mol_3d
                )

                ids = (
                    st.session_state.conformer_ids
                )

                if not ids:
                    st.warning(
                        "No conformers available."
                    )

                else:

                    selected = st.selectbox(
                        "Active conformer",
                        ids,
                        index=min(
                            st.session_state.selected_conformer,
                            len(ids) - 1,
                        ),
                    )

                    st.session_state.selected_conformer = (
                        int(selected)
                    )

                    ligand_pdb = molecule_to_pdb(
                        mol3d,
                        selected,
                    )

                    viewer_pdb = ligand_pdb

                    viewer_mode = (
                        "Ligand only"
                    )

                    if (
                        st.session_state.protein_text
                    ):

                        show_complex = st.checkbox(
                            "Show protein + ligand",
                            value=True,
                        )

                        if show_complex:

                            viewer_pdb = (
                                combine_protein_ligand(
                                    st.session_state.protein_text,
                                    ligand_pdb,
                                )
                            )

                            viewer_mode = (
                                "Protein + ligand"
                            )

                    st.caption(
                        f"Displaying: {viewer_mode}"
                    )

                    viewer_hash = hashlib.md5(
                        viewer_pdb.encode(
                            "utf-8"
                        )
                    ).hexdigest()[:12]

                    path = None

                    try:

                        path = temp_structure_file(
                            viewer_pdb,
                            ".pdb",
                        )

                        if st.session_state.molstar_dark:

                            st.markdown(
                                """
                                <style>
                                iframe {
                                    border-radius: 14px;
                                }
                                </style>
                                """,
                                unsafe_allow_html=True,
                            )

                        st_molstar(
                            path,
                            height="700px",
                            key=f"molstar_{viewer_hash}",
                        )

                    except Exception as exc:

                        st.error(
                            f"Mol* viewer error: {exc}"
                        )

                    finally:

                        if path and os.path.exists(
                            path
                        ):

                            try:
                                os.remove(path)
                            except OSError:
                                pass


# ================================================================
# ANALYSIS
# ================================================================

with tab_analysis:

    st.header(":material/analytics: Molecular Analysis")

    if st.session_state.mol is None:

        st.info(
            "No active molecule."
        )

    else:

        mol = st.session_state.mol

        a1, a2, a3, a4, a5 = st.columns(5)

        a1.metric(
            "MW",
            f"{Descriptors.MolWt(mol):.2f}",
        )

        a2.metric(
            "LogP",
            f"{Descriptors.MolLogP(mol):.2f}",
        )

        a3.metric(
            "TPSA",
            f"{Descriptors.TPSA(mol):.2f}",
        )

        a4.metric(
            "HBD",
            Descriptors.NumHDonors(mol),
        )

        a5.metric(
            "HBA",
            Descriptors.NumHAcceptors(mol),
        )

        st.divider()

        analysis_type = st.selectbox(
            "Analysis",
            [
                "Identifiers",
                "Physicochemical",
                "Drug-Likeness",
                "PAINS",
                "Structure",
            ],
        )

        if analysis_type == "Identifiers":

            st.subheader(
                "Identifiers"
            )

            try:
                inchi = Chem.MolToInchi(mol)
            except Exception:
                inchi = "Unavailable"

            try:
                inchikey = Chem.MolToInchiKey(mol)
            except Exception:
                inchikey = "Unavailable"

            data = {
                "Canonical SMILES": molecule_to_smiles(mol),
                "InChI": inchi,
                "InChIKey": inchikey,
                "Formula": rdMolDescriptors.CalcMolFormula(mol),
            }

            for name, value in data.items():

                st.text_input(
                    name,
                    value=str(value),
                    disabled=True,
                    key=f"id_{safe_key(name)}",
                )

        elif analysis_type == "Physicochemical":

            st.subheader(
                "Physicochemical Properties"
            )

            st.dataframe(
                property_dataframe(mol),
                hide_index=True,
                use_container_width=True,
            )

        elif analysis_type == "Drug-Likeness":

            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            rot = Lipinski.NumRotatableBonds(mol)
            tpsa = Descriptors.TPSA(mol)

            rules = {
                "Lipinski MW": mw <= 500,
                "Lipinski LogP": logp <= 5,
                "Lipinski HBD": hbd <= 5,
                "Lipinski HBA": hba <= 10,
                "Veber Rotatable Bonds": rot <= 10,
                "Veber TPSA": tpsa <= 140,
            }

            st.metric(
                "QED",
                f"{QED.qed(mol):.3f}",
            )

            st.metric(
                "ESOL LogS",
                f"{predict_esol(mol):.3f}",
            )

            rule_df = pd.DataFrame(
                [
                    {
                        "Rule": name,
                        "Result": (
                            "PASS"
                            if passed
                            else "FAIL"
                        ),
                    }
                    for name, passed
                    in rules.items()
                ]
            )

            st.dataframe(
                rule_df,
                hide_index=True,
                use_container_width=True,
            )

        elif analysis_type == "PAINS":

            matches = PAINS.GetMatches(
                mol
            )

            if not matches:

                st.success(
                    "No PAINS alerts detected."
                )

            else:

                st.error(
                    f"{len(matches)} PAINS alert(s) detected."
                )

                for i, match in enumerate(
                    matches,
                    start=1,
                ):

                    st.warning(
                        f"Alert {i}: "
                        f"{match.GetDescription()}"
                    )

        else:

            st.subheader(
                "Structure Details"
            )

            ring_info = mol.GetRingInfo()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Rings",
                ring_info.NumRings(),
            )

            c2.metric(
                "Aromatic Rings",
                rdMolDescriptors.CalcNumAromaticRings(
                    mol
                ),
            )

            c3.metric(
                "Formal Charge",
                Chem.GetFormalCharge(mol),
            )

            c4.metric(
                "CSP3",
                f"{rdMolDescriptors.CalcFractionCSP3(mol):.3f}",
            )

            st.subheader(
                "Atoms"
            )

            atom_rows = []

            for atom in mol.GetAtoms():

                atom_rows.append(
                    {
                        "Index": atom.GetIdx(),
                        "Element": atom.GetSymbol(),
                        "Atomic Number": atom.GetAtomicNum(),
                        "Charge": atom.GetFormalCharge(),
                        "Aromatic": atom.GetIsAromatic(),
                        "Hybridization": str(
                            atom.GetHybridization()
                        ),
                        "Implicit H": atom.GetTotalNumHs(),
                    }
                )

            st.dataframe(
                pd.DataFrame(atom_rows),
                hide_index=True,
                use_container_width=True,
            )


# ================================================================
# GRAPH LABORATORY
# ================================================================

with tab_graphs:

    st.header(":material/graph_2: Graph Laboratory")

    if st.session_state.mol is None:

        st.info(
            "Load a molecule first."
        )

    else:

        import plotly.graph_objects as go

        mol = st.session_state.mol

        graph_type = st.selectbox(
            "Graph type",
            [
                "Molecular Properties",
                "Atom Composition",
                "Bond Distribution",
                "Ring Distribution",
                "Drug-Likeness",
                "Conformer Energies",
            ],
        )

        height = st.slider(
            "Graph height",
            300,
            1000,
            550,
            50,
        )

        if graph_type == "Molecular Properties":

            values = {
                "MW": Descriptors.MolWt(mol),
                "LogP": Descriptors.MolLogP(mol),
                "TPSA": Descriptors.TPSA(mol),
                "HBD": Descriptors.NumHDonors(mol),
                "HBA": Descriptors.NumHAcceptors(mol),
                "RotB": Lipinski.NumRotatableBonds(mol),
            }

            fig = go.Figure(
                go.Bar(
                    x=list(values),
                    y=list(values.values()),
                )
            )

            fig.update_layout(
                title="Molecular Properties",
                height=height,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        elif graph_type == "Atom Composition":

            counts = {}

            for atom in mol.GetAtoms():

                symbol = atom.GetSymbol()

                counts[symbol] = (
                    counts.get(symbol, 0)
                    + 1
                )

            fig = go.Figure(
                go.Pie(
                    labels=list(counts),
                    values=list(
                        counts.values()
                    ),
                    hole=0.35,
                )
            )

            fig.update_layout(
                title="Atomic Composition",
                height=height,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        elif graph_type == "Bond Distribution":

            counts = {}

            for bond in mol.GetBonds():

                name = str(
                    bond.GetBondType()
                )

                counts[name] = (
                    counts.get(name, 0)
                    + 1
                )

            fig = go.Figure(
                go.Bar(
                    x=list(counts),
                    y=list(counts.values()),
                )
            )

            fig.update_layout(
                title="Bond Distribution",
                height=height,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        elif graph_type == "Ring Distribution":

            values = {
                "Total Rings":
                    rdMolDescriptors.CalcNumRings(mol),

                "Aromatic":
                    rdMolDescriptors.CalcNumAromaticRings(mol),

                "Aliphatic":
                    rdMolDescriptors.CalcNumAliphaticRings(mol),

                "Saturated":
                    rdMolDescriptors.CalcNumSaturatedRings(mol),
            }

            fig = go.Figure(
                go.Bar(
                    x=list(values),
                    y=list(values.values()),
                )
            )

            fig.update_layout(
                title="Ring Distribution",
                height=height,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        elif graph_type == "Drug-Likeness":

            names = [
                "MW",
                "LogP",
                "TPSA",
                "HBD",
                "HBA",
            ]

            vals = [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
            ]

            maximum = max(vals) or 1

            normalized = [
                x / maximum * 100
                for x in vals
            ]

            fig = go.Figure()

            fig.add_trace(
                go.Scatterpolar(
                    r=normalized,
                    theta=names,
                    fill="toself",
                )
            )

            fig.update_layout(
                title="Normalized Drug-Likeness Profile",
                height=height,
                polar={
                    "radialaxis": {
                        "visible": True,
                        "range": [0, 100],
                    }
                },
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            if st.session_state.mol_3d is None:

                st.info(
                    "Generate conformers first."
                )

            else:

                mol3d = (
                    st.session_state.mol_3d
                )

                ff_name = st.selectbox(
                    "Force field",
                    [
                        "MMFF94",
                        "MMFF94s",
                        "UFF",
                    ],
                    key="energy_graph_ff",
                )

                energies = []

                for cid in range(
                    mol3d.GetNumConformers()
                ):

                    energy = calculate_conformer_energy(
                        mol3d,
                        cid,
                        ff_name,
                    )

                    energies.append(
                        energy
                    )

                fig = go.Figure(
                    go.Scatter(
                        x=list(
                            range(
                                len(energies)
                            )
                        ),
                        y=energies,
                        mode="lines+markers",
                    )
                )

                fig.update_layout(
                    title="Conformer Energy",
                    xaxis_title="Conformer",
                    yaxis_title="Energy",
                    height=height,
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )


# ================================================================
# CONFORMER LABORATORY
# ================================================================

with tab_conformers:

    st.header(":material/cyclone: Conformer Laboratory")

    if st.session_state.mol_3d is None:

        st.info(
            "Generate 3D conformers first."
        )

    else:

        mol3d = st.session_state.mol_3d

        ff = st.selectbox(
            "Force field",
            [
                "MMFF94",
                "MMFF94s",
                "UFF",
            ],
            key="conformer_force_field",
        )

        c1, c2 = st.columns(2)

        with c1:

            if st.button(
                "Optimize Selected",
                use_container_width=True,
            ):

                cid = (
                    st.session_state.selected_conformer
                )

                result = optimize_conformer(
                    mol3d,
                    cid,
                    ff,
                    int(global_opt_iters),
                )

                st.session_state.optimization_results[
                    cid
                ] = result

                st.rerun()

        with c2:

            if st.button(
                "Optimize All",
                use_container_width=True,
            ):

                with st.spinner(
                    "Optimizing conformers..."
                ):

                    results = optimize_all_conformers(
                        mol3d,
                        ff,
                        int(global_opt_iters),
                    )

                st.session_state.optimization_results = (
                    results
                )

                st.success(
                    "Optimization completed."
                )

        rows = []

        for cid in range(
            mol3d.GetNumConformers()
        ):

            energy = calculate_conformer_energy(
                mol3d,
                cid,
                ff,
            )

            result = (
                st.session_state
                .optimization_results
                .get(cid)
            )

            rows.append(
                {
                    "Conformer": cid,
                    "Energy": (
                        round(energy, 6)
                        if energy is not None
                        else None
                    ),
                    "Optimization": (
                        result["status"]
                        if result
                        else "Not run"
                    ),
                }
            )

        df = pd.DataFrame(
            rows
        )

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
        )


# ================================================================
# QUANTUM
# ================================================================

with tab_quantum:

    st.header(":material/graph_5: Quantum Chemistry")

    if st.session_state.mol is None:

        st.info(
            "Load a molecule first."
        )

    elif not PYSCF_AVAILABLE:

        st.warning(
            "PySCF is not installed."
        )

        st.code(
            "pip install pyscf"
        )

    else:

        q1, q2 = st.columns(2)

        with q1:

            functional = st.selectbox(
                "DFT Functional",
                [
                    "b3lyp",
                    "pbe",
                    "pbe0",
                    "bp86",
                ],
            )

            basis = st.selectbox(
                "Basis",
                [
                    "sto-3g",
                    "3-21g",
                    "6-31g",
                    "6-31g*",
                    "6-31+g*",
                ],
            )

            charge = st.number_input(
                "Charge",
                min_value=-20,
                max_value=20,
                value=0,
            )

        with q2:

            spin = st.number_input(
                "Spin multiplicity parameter",
                min_value=0,
                max_value=20,
                value=0,
            )

            max_cycle = st.number_input(
                "SCF Max Cycles",
                min_value=1,
                max_value=1000,
                value=50,
            )

            conv_tol = st.number_input(
                "SCF Convergence",
                min_value=1e-12,
                max_value=1e-3,
                value=1e-9,
                format="%.1e",
            )

        if st.button(
            ":material/motion_play: Run DFT",
            type="primary",
        ):

            with st.spinner(
                "Running PySCF..."
            ):

                try:

                    result = run_pyscf(
                        st.session_state.mol,
                        basis=basis,
                        functional=functional,
                        charge=int(charge),
                        spin=int(spin),
                        max_cycle=int(max_cycle),
                        conv_tol=float(conv_tol),
                    )

                    st.session_state.quantum_results = (
                        result
                    )

                except Exception as exc:

                    st.error(
                        f"DFT calculation failed: {exc}"
                    )

        result = (
            st.session_state.quantum_results
        )

        if result:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "HOMO",
                f"{result['homo_ev']:.4f} eV",
            )

            c2.metric(
                "LUMO",
                f"{result['lumo_ev']:.4f} eV",
            )

            c3.metric(
                "Gap",
                f"{result['gap_ev']:.4f} eV",
            )

            c4.metric(
                "SCF Energy",
                f"{result['scf_energy_hartree']:.8f} Ha",
            )

            st.write(
                "SCF status:",
                result["convergence"],
            )

            st.subheader(
                "Molecular Orbital Energies"
            )

            mo_df = pd.DataFrame(
                {
                    "MO": list(
                        range(
                            len(
                                result[
                                    "mo_energies_ev"
                                ]
                            )
                        )
                    ),
                    "Energy (eV)": result[
                        "mo_energies_ev"
                    ],
                }
            )

            st.dataframe(
                mo_df,
                hide_index=True,
                use_container_width=True,
            )

            if result["charges"] is not None:

                st.subheader(
                    "Mulliken Data"
                )

                charge_df = pd.DataFrame(
                    {
                        "Atom": list(
                            range(
                                len(
                                    result[
                                        "charges"
                                    ]
                                )
                            )
                        ),
                        "Value": result[
                            "charges"
                        ],
                    }
                )

                st.dataframe(
                    charge_df,
                    hide_index=True,
                    use_container_width=True,
                )


# ================================================================
# OPENMM
# ================================================================

with tab_md:

    st.header(":material/device_thermostat: OpenMM Molecular Dynamics")

    if not OPENMM_AVAILABLE:

        st.warning(
            "OpenMM is not installed."
        )

        st.code(
            "pip install openmm"
        )

    elif not st.session_state.protein_bytes:

        st.info(
            "Load a protein PDB in the Protein workspace first."
        )

    else:

        c1, c2 = st.columns(2)

        with c1:

            temperature = st.number_input(
                "Temperature (K)",
                min_value=1.0,
                max_value=2000.0,
                value=300.0,
                step=10.0,
            )

            steps = st.number_input(
                "Integration steps",
                min_value=0,
                max_value=10000000,
                value=1000,
                step=100,
            )

            timestep = st.number_input(
                "Timestep (fs)",
                min_value=0.001,
                max_value=10.0,
                value=2.0,
                step=0.1,
            )

        with c2:

            friction = st.number_input(
                "Friction (1/ps)",
                min_value=0.01,
                max_value=100.0,
                value=1.0,
                step=0.1,
            )

            minimize = st.checkbox(
                "Minimize before dynamics",
                value=True,
            )

            nonbonded = st.selectbox(
                "Nonbonded method",
                [
                    "NoCutoff",
                    "CutoffNonPeriodic",
                    "CutoffPeriodic",
                ],
            )

        if st.button(
            "🌡️ Run OpenMM",
            type="primary",
        ):

            try:

                with st.spinner(
                    "Running OpenMM..."
                ):

                    result = run_openmm(
                        st.session_state.protein_bytes,
                        steps=int(steps),
                        temperature=float(
                            temperature
                        ),
                        timestep_fs=float(
                            timestep
                        ),
                        friction_per_ps=float(
                            friction
                        ),
                        minimize=minimize,
                        nonbonded=nonbonded,
                    )

                st.session_state.md_results = result

                st.success(
                    "OpenMM simulation completed."
                )

            except Exception as exc:

                st.error(
                    f"OpenMM failed: {exc}"
                )

        if st.session_state.md_results:

            result = (
                st.session_state.md_results
            )

            st.metric(
                "Potential Energy",
                (
                    f"{result['potential_energy_kj_mol']:.4f} "
                    "kJ/mol"
                ),
            )


# ================================================================
# BATCH
# ================================================================

with tab_batch:

    st.header(":material/lab_research: Batch Laboratory")

    batch_file = st.file_uploader(
        "Upload SDF",
        type=["sdf"],
        key="batch_sdf",
    )

    smiles_text = st.text_area(
        "Or paste one SMILES per line",
        height=150,
        key="batch_smiles",
    )

    if st.button(
        "Run Batch Analysis",
        type="primary",
    ):

        molecules = []

        if batch_file is not None:

            try:

                molecules.extend(
                    parse_sdf_bytes(
                        batch_file.getvalue()
                    )
                )

            except Exception as exc:

                st.error(
                    f"SDF error: {exc}"
                )

        if smiles_text.strip():

            for line in smiles_text.splitlines():

                line = line.strip()

                if not line:
                    continue

                mol = Chem.MolFromSmiles(
                    line
                )

                if mol is not None:
                    molecules.append(
                        mol
                    )

        if not molecules:

            st.warning(
                "No valid molecules found."
            )

        else:

            rows = []

            for index, mol in enumerate(
                molecules,
                start=1,
            ):

                rows.append(
                    {
                        "ID": index,
                        "SMILES": molecule_to_smiles(mol),
                        "Formula": rdMolDescriptors.CalcMolFormula(mol),
                        "MW": round(
                            Descriptors.MolWt(mol),
                            3,
                        ),
                        "LogP": round(
                            Descriptors.MolLogP(mol),
                            3,
                        ),
                        "TPSA": round(
                            Descriptors.TPSA(mol),
                            3,
                        ),
                        "HBD": Descriptors.NumHDonors(mol),
                        "HBA": Descriptors.NumHAcceptors(mol),
                        "RotB": Lipinski.NumRotatableBonds(mol),
                        "QED": round(
                            QED.qed(mol),
                            4,
                        ),
                        "PAINS": len(
                            PAINS.GetMatches(mol)
                        ),
                    }
                )

            result_df = pd.DataFrame(
                rows
            )

            st.session_state.batch_results = (
                result_df
            )

    if st.session_state.batch_results is not None:

        st.dataframe(
            st.session_state.batch_results,
            hide_index=True,
            use_container_width=True,
        )

        csv = (
            st.session_state
            .batch_results
            .to_csv(index=False)
        )

        st.download_button(
            ":material/csv: Download CSV",
            data=csv,
            file_name="openlab_batch.csv",
            mime="text/csv",
        )


# ================================================================
# EXPORT
# ================================================================

with tab_export:

    st.header(":material/publish: Export Center")

    if st.session_state.mol is None:

        st.info(
            "No active molecule."
        )

    else:

        mol = st.session_state.mol

        smiles = molecule_to_smiles(
            mol
        )

        try:
            inchi = Chem.MolToInchi(
                mol
            )
        except Exception:
            inchi = "Unavailable"

        try:
            inchikey = Chem.MolToInchiKey(
                mol
            )
        except Exception:
            inchikey = "Unavailable"

        st.subheader(
            "Molecule"
        )

        st.code(
            smiles,
            language="text",
        )

        c1, c2 = st.columns(2)

        with c1:

            st.download_button(
                ":material/download_2: SMILES",
                data=smiles,
                file_name="molecule.smi",
                mime="text/plain",
            )

            st.download_button(
                ":material/download_2: InChI",
                data=inchi,
                file_name="molecule.inchi",
                mime="text/plain",
            )

            st.download_button(
                ":material/download_2: InChIKey",
                data=inchikey,
                file_name="molecule.inchikey",
                mime="text/plain",
            )

        with c2:

            mol_block = mol_to_molblock(
                mol
            )

            sdf = mol_to_sdf(
                mol
            )

            xyz = None

            try:
                xyz = mol_to_xyz(
                    mol
                )
            except Exception:
                pass

            st.download_button(
                ":material/download_2: MOL",
                data=mol_block,
                file_name="molecule.mol",
                mime="chemical/x-mdl-molfile",
            )

            st.download_button(
                ":material/download_2: SDF",
                data=sdf,
                file_name="molecule.sdf",
                mime="chemical/x-mdl-sdfile",
            )

            if xyz:

                st.download_button(
                    ":material/download_2: XYZ",
                    data=xyz,
                    file_name="molecule.xyz",
                    mime="chemical/x-xyz",
                )

        st.divider()

        st.subheader(
            "3D Exports"
        )

        if st.session_state.mol_3d is None:

            st.info(
                "Generate a 3D structure first."
            )

        else:

            mol3d = (
                st.session_state.mol_3d
            )

            cid = (
                st.session_state.selected_conformer
            )

            try:

                pdb = molecule_to_pdb(
                    mol3d,
                    cid,
                )

                st.download_button(
                    ":material/download_2: Ligand PDB",
                    data=pdb,
                    file_name="molecule.pdb",
                    mime="chemical/x-pdb",
                )

            except Exception as exc:

                st.error(
                    f"PDB export failed: {exc}"
                )

            if st.session_state.protein_text:

                st.divider()

                st.subheader(
                    "Protein / Complex"
                )

                protein_pdb = (
                    st.session_state.protein_bytes
                )

                st.download_button(
                    ":material/download_2: Original Protein PDB",
                    data=protein_pdb,
                    file_name="protein.pdb",
                    mime="chemical/x-pdb",
                )

                try:

                    complex_pdb = (
                        combine_protein_ligand(
                            st.session_state.protein_text,
                            pdb,
                        )
                    )

                    st.download_button(
                        ":material/download_2: Protein + Ligand Complex",
                        data=complex_pdb,
                        file_name="protein_ligand_complex.pdb",
                        mime="chemical/x-pdb",
                    )

                except Exception as exc:

                    st.error(
                        f"Complex export failed: {exc}"
                    )


# ================================================================
# FOOTER
# ================================================================

st.divider()

footer_left, footer_right = st.columns(
    [3, 1]
)

with footer_left:
    st.subheader(":material/info: About")
    st.caption(
        ":material/genetics: OpenLab -- Build with • RDKit + Ketcher + Mol* + optional PySCF/OpenMM"
    )
    st.caption(
        ":material/identity_platform: Made by Dhruv Meghwal :material/globe: Github Profile [@Anonymous-25](https://github.com/Anonymous-25)"
    )
with footer_right:

    st.caption(
        f"Active source: "
        f"{st.session_state.molecule_source}"
    )
