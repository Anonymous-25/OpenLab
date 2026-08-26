# ==========================================
# BIOCHEM STUDIO ULTIMATE
# Foundation Layer
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np

import tempfile
import requests
import traceback
import json
import os
import io
import time

import io
import os
import json
import pickle
import tempfile
import traceback

import numpy as np
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import AllChem

from datetime import datetime
import io
import os
import tempfile
import joblib

import numpy as np
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    Crippen,
    Lipinski,
    rdMolDescriptors,
    AllChem,
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
)

from sklearn.linear_model import (
    Ridge,
    LogisticRegression,
)

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# ------------------------------------------
# RDKIT
# ------------------------------------------

from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    Lipinski,
    QED,
    Crippen,
    AllChem,
    rdMolDescriptors,
    Draw,
    FilterCatalog,
    MACCSkeys,
)
# ------------------------------------------
# VISUALIZATION
# ------------------------------------------

import py3Dmol
from stmol import showmol
from streamlit_ketcher import st_ketcher

# ------------------------------------------
# OPTIONAL SCIENTIFIC ENGINES
# ------------------------------------------

try:
    from pyscf import gto, dft, scf
    PYSCF_AVAILABLE = True
except Exception:
    PYSCF_AVAILABLE = False

try:
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    OPENMM_AVAILABLE = True
except Exception:
    OPENMM_AVAILABLE = False

try:
    import deepchem as dc
    DEEPCHEM_AVAILABLE = True
except Exception:
    DEEPCHEM_AVAILABLE = False



try:
    from openff.toolkit import Molecule as OFFMolecule
    from openff.toolkit import ForceField as OFFForceField
    from openff.units import unit as off_unit

    OPENFF_AVAILABLE = True
except Exception:
    OPENFF_AVAILABLE = False







st.set_page_config(
    page_title="BioChem Studio Ultimate",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)




DRACULA = {
    "background": "#282A36",
    "current": "#44475A",
    "foreground": "#F8F8F2",
    "comment": "#6272A4",
    "cyan": "#8BE9FD",
    "green": "#50FA7B",
    "orange": "#FFB86C",
    "pink": "#FF79C6",
    "purple": "#BD93F9",
    "red": "#FF5555",
    "yellow": "#F1FA8C"
}




st.markdown(
"""
<style>

.main {
    background-color: #282A36;
}

.block-container {
    padding-top: 1rem;
}

[data-testid="stSidebar"] {
    background-color: #21222C;
}

.metric-card {
    border-radius:12px;
    padding:15px;
    background:#44475A;
}

</style>
""",
unsafe_allow_html=True
)




st.title("🧬 BioChem Studio Ultimate")

st.caption(
    """
    Molecular Modeling • Quantum Chemistry • Docking •
    Molecular Dynamics • AI Drug Discovery
    """
)




engines = {
    "RDKit": True,
    "PySCF": PYSCF_AVAILABLE,
    "OpenMM": OPENMM_AVAILABLE,
    "DeepChem": DEEPCHEM_AVAILABLE
}



st.sidebar.header("Installed Engines")

for name, state in engines.items():

    if state:
        st.sidebar.success(f"{name}")
    else:
        st.sidebar.error(f"{name}")




if "mol" not in st.session_state:
    st.session_state.mol = None

if "smiles" not in st.session_state:
    st.session_state.smiles = ""

# ============================================================
# CENTRAL STRUCTURE STATE
# ============================================================

if "protein_mol" not in st.session_state:
    st.session_state.protein_mol = None

if "protein_pdb_text" not in st.session_state:
    st.session_state.protein_pdb_text = None

if "protein_name" not in st.session_state:
    st.session_state.protein_name = None

if "protein_repair_report" not in st.session_state:
    st.session_state.protein_repair_report = []

if "protein_source" not in st.session_state:
    st.session_state.protein_source = None

if "docking_results" not in st.session_state:
    st.session_state.docking_results = None

if "quantum_results" not in st.session_state:
    st.session_state.quantum_results = None

if "md_results" not in st.session_state:
    st.session_state.md_results = None



@st.cache_resource
def load_pains():

    params = FilterCatalog.FilterCatalogParams()

    params.AddCatalog(
        FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS
    )

    return FilterCatalog.FilterCatalog(params)

PAINS_CATALOG = load_pains()





def log_message(message):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open("biochem.log", "a") as f:

        f.write(
            f"[{timestamp}] {message}\n"
        )



@st.cache_data(show_spinner=False)
def fetch_pubchem_name(smiles):

    try:

        url = (
            "https://pubchem.ncbi.nlm.nih.gov/"
            "rest/pug/compound/smiles/"
            f"{requests.utils.quote(smiles)}"
            "/property/IUPACName/JSON"
        )

        response = requests.get(
            url,
            timeout=5
        )

        if response.status_code == 200:

            data = response.json()

            return data[
                "PropertyTable"
            ]["Properties"][0]["IUPACName"]

    except Exception:

        pass

    return "Unavailable"





MODULE = st.sidebar.radio(
    "Workspace",
    [
        "Molecule Builder",
        "3D Viewer",
        "Descriptors",
        "Drug Discovery",
        "Quantum Chemistry",
        "Molecular Interactions",
        "Molecular Dynamics",
        "Export Center"
    ]
)




def load_smiles(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    mol = Chem.AddHs(mol)

    return mol



def show_exception(err):

    st.error(str(err))

    with st.expander("Technical Details"):

        st.code(
            traceback.format_exc()
        )

# ============================================================
# PDB REPAIR ENGINE
# ============================================================

def repair_pdb_text(pdb_text):
    """
    Conservative PDB cleanup for OpenMM.

    IMPORTANT:
    This function does NOT delete duplicate atom names.
    It only:
      - removes malformed short ATOM/HETATM records
      - handles alternate locations conservatively
      - removes exact duplicate records
      - preserves chemically meaningful atoms
      - ensures END record
    """

    lines = pdb_text.splitlines()

    cleaned = []
    report = []

    seen_exact = set()
    selected_altloc = {}

    for line in lines:

        if not line.strip():
            continue

        record = line[0:6].strip()

        # --------------------------------------------------
        # ATOM / HETATM
        # --------------------------------------------------

        if record in ("ATOM", "HETATM"):

            if len(line) < 54:
                report.append(
                    f"Removed malformed {record} record"
                )
                continue

            atom_name = line[12:16].strip()
            altloc = line[16:17].strip()
            residue_name = line[17:20].strip()
            chain_id = line[21:22].strip()
            residue_number = line[22:26].strip()
            insertion_code = line[26:27].strip()

            # Coordinates
            x = line[30:38].strip()
            y = line[38:46].strip()
            z = line[46:54].strip()

            # --------------------------------------------------
            # Alternate locations
            # --------------------------------------------------

            residue_key = (
                chain_id,
                residue_number,
                insertion_code,
                residue_name,
                atom_name,
            )

            if altloc:

                if residue_key not in selected_altloc:

                    # Prefer A over B/C/etc.
                    selected_altloc[residue_key] = altloc

                chosen = selected_altloc[residue_key]

                if altloc != chosen:
                    report.append(
                        f"Removed alternate location "
                        f"{atom_name} "
                        f"in {residue_name} "
                        f"{chain_id}{residue_number}"
                    )
                    continue

                # Convert selected altloc to blank
                line = (
                    line[:16]
                    + " "
                    + line[17:]
                )

            # --------------------------------------------------
            # EXACT duplicate record detection
            # --------------------------------------------------

            exact_key = (
                record,
                chain_id,
                residue_number,
                insertion_code,
                residue_name,
                atom_name,
                x,
                y,
                z,
            )

            if exact_key in seen_exact:

                report.append(
                    f"Removed exact duplicate record "
                    f"{atom_name} in "
                    f"{residue_name} "
                    f"{chain_id}{residue_number}"
                )

                continue

            seen_exact.add(exact_key)

            cleaned.append(line)

        else:

            cleaned.append(line)

    # ------------------------------------------------------
    # END
    # ------------------------------------------------------

    cleaned = [
        line
        for line in cleaned
        if line.strip() != "END"
    ]

    cleaned.append("END")

    return (
        "\n".join(cleaned) + "\n",
        report,
    )
def clean_pdb_text(pdb_text):
    """
    Basic PDB cleanup before OpenMM.
    """

    repaired_lines = []
    report = []

    seen_atoms = set()

    for line in pdb_text.splitlines():

        if not (
            line.startswith("ATOM")
            or line.startswith("HETATM")
        ):
            repaired_lines.append(line)
            continue

        atom_name = line[12:16].strip()
        res_name = line[17:20].strip()
        chain_id = line[21].strip()
        res_seq = line[22:26].strip()

        atom_key = (
            atom_name,
            res_name,
            chain_id,
            res_seq,
        )

        # Duplicate atom
        if atom_key in seen_atoms:

            report.append(
                f"Removed duplicate atom "
                f"{atom_name} in "
                f"{res_name} "
                f"{chain_id}{res_seq}"
            )

            continue

        seen_atoms.add(atom_key)

        # Remove alternate locations
        altloc = line[16]

        if altloc not in (" ", "A"):

            report.append(
                f"Removed alternate location "
                f"{atom_name} ({altloc})"
            )

            continue

        repaired_lines.append(line)

    return (
        "\n".join(repaired_lines),
        report,
    )
# =====================================================
# MOLECULAR INTERACTION ANALYSIS HELPERS
# =====================================================

def get_atom_element(atom):
    """Return normalized atomic symbol."""
    return atom.GetSymbol().upper()


def get_atom_coords(mol, atom_idx, conf_id=0):
    """Return XYZ coordinates for an atom."""
    conf = mol.GetConformer(conf_id)
    pos = conf.GetAtomPosition(atom_idx)

    return np.array(
        [pos.x, pos.y, pos.z],
        dtype=float
    )


def distance_between_atoms(
    mol1,
    idx1,
    mol2,
    idx2,
    conf1=0,
    conf2=0,
):
    """Calculate distance between atoms in Angstrom."""

    p1 = get_atom_coords(
        mol1,
        idx1,
        conf1
    )

    p2 = get_atom_coords(
        mol2,
        idx2,
        conf2
    )

    return float(
        np.linalg.norm(p1 - p2)
    )


def get_atom_name(atom):
    """
    Best-effort atom name.
    RDKit PDB imports may store the original atom
    name as a PDB residue property.
    """

    for prop in [
        "_TriposAtomName",
        "atomName",
        "name",
    ]:

        if atom.HasProp(prop):

            try:
                return atom.GetProp(prop)

            except Exception:
                pass

    return (
        f"{atom.GetSymbol()}{atom.GetIdx() + 1}"
    )


def get_residue_info(atom):
    """Extract PDB residue information."""

    info = {
        "residue": "UNK",
        "residue_number": "",
        "chain": "",
        "insertion_code": "",
    }

    try:

        if atom.HasProp(
            "PDBResidueInfo"
        ):

            pdb_info = atom.GetPDBResidueInfo()

            info["residue"] = (
                pdb_info.GetResidueName()
                .strip()
            )

            info["residue_number"] = (
                pdb_info.GetResidueNumber()
            )

            info["chain"] = (
                pdb_info.GetChainId()
                .strip()
            )

            info["insertion_code"] = (
                pdb_info.GetInsertionCode()
                .strip()
            )

    except Exception:
        pass

    return info


def is_hbond_donor(
    atom
):
    """
    Approximate H-bond donor classification.

    N/O/S atoms carrying at least one hydrogen
    are considered possible donors.
    """

    element = get_atom_element(
        atom
    )

    if element not in {
        "N",
        "O",
        "S",
    }:

        return False

    return any(
        neighbor.GetAtomicNum() == 1
        for neighbor in atom.GetNeighbors()
    )


def is_hbond_acceptor(
    atom
):
    """
    Approximate H-bond acceptor classification.

    This is a geometric screening method rather than
    a full quantum-chemical hydrogen-bond assignment.
    """

    element = get_atom_element(
        atom
    )

    if element == "O":
        return True

    if element == "S":
        return True

    if element == "N":

        # Positively charged N is generally not
        # considered an H-bond acceptor.
        if atom.GetFormalCharge() > 0:
            return False

        # Amide-like nitrogen:
        # N-C(=O)
        for bond in atom.GetBonds():

            other = bond.GetOtherAtom(
                atom
            )

            if (
                other.GetSymbol() == "C"
                and any(
                    b.GetBondType()
                    == Chem.BondType.DOUBLE
                    and b.GetOtherAtom(
                        other
                    ).GetSymbol() == "O"
                    for b in other.GetBonds()
                )
            ):

                return False

        return True

    return False


def classify_hydrophobic_atom(
    atom
):
    """
    Simple hydrophobic atom classification.
    Carbon and halogens are treated as hydrophobic
    candidates.
    """

    return get_atom_element(
        atom
    ) in {
        "C",
        "F",
        "CL",
        "BR",
        "I",
    }


def get_ligand_atom_dataframe(
    ligand
):
    """Create a detailed ligand atom table."""

    rows = []

    for atom in ligand.GetAtoms():

        rows.append(
            {
                "Atom": atom.GetIdx() + 1,
                "Element": atom.GetSymbol(),
                "Formal Charge":
                    atom.GetFormalCharge(),
                "HBD":
                    is_hbond_donor(atom),
                "HBA":
                    is_hbond_acceptor(atom),
                "Hydrophobic":
                    classify_hydrophobic_atom(
                        atom
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def get_protein_atom_dataframe(
    protein
):
    """Create a detailed protein atom table."""

    rows = []

    for atom in protein.GetAtoms():

        residue = get_residue_info(
            atom
        )

        rows.append(
            {
                "Atom": atom.GetIdx() + 1,
                "Element": atom.GetSymbol(),
                "Residue":
                    residue["residue"],
                "Residue Number":
                    residue["residue_number"],
                "Chain":
                    residue["chain"],
                "HBD":
                    is_hbond_donor(atom),
                "HBA":
                    is_hbond_acceptor(atom),
                "Hydrophobic":
                    classify_hydrophobic_atom(
                        atom
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def analyze_ligand_protein_contacts(
    protein,
    ligand,
    contact_cutoff=4.0,
    hbond_cutoff=3.5,
    hydrophobic_cutoff=4.0,
):
    """
    Analyze protein-ligand contacts.

    Returns:
        contacts
        hydrogen_bonds
        hydrophobic_contacts
    """

    contacts = []
    hydrogen_bonds = []
    hydrophobic_contacts = []

    protein_atoms = list(
        protein.GetAtoms()
    )

    ligand_atoms = list(
        ligand.GetAtoms()
    )

    for p_atom in protein_atoms:

        p_idx = p_atom.GetIdx()

        p_residue = get_residue_info(
            p_atom
        )

        for l_atom in ligand_atoms:

            l_idx = l_atom.GetIdx()

            try:

                distance = (
                    distance_between_atoms(
                        protein,
                        p_idx,
                        ligand,
                        l_idx,
                    )
                )

            except Exception:

                continue

            # -----------------------------------------
            # General contact
            # -----------------------------------------

            if distance <= contact_cutoff:

                contacts.append(
                    {
                        "Protein Atom":
                            p_idx + 1,

                        "Ligand Atom":
                            l_idx + 1,

                        "Protein Element":
                            p_atom.GetSymbol(),

                        "Ligand Element":
                            l_atom.GetSymbol(),

                        "Residue":
                            p_residue[
                                "residue"
                            ],

                        "Residue Number":
                            p_residue[
                                "residue_number"
                            ],

                        "Chain":
                            p_residue[
                                "chain"
                            ],

                        "Distance (Å)":
                            round(
                                distance,
                                3,
                            ),

                        "Type":
                            "Contact",
                    }
                )

            # -----------------------------------------
            # Hydrogen bonds
            # -----------------------------------------

            hbond_possible = (
                distance <= hbond_cutoff
                and (
                    (
                        is_hbond_donor(
                            p_atom
                        )
                        and is_hbond_acceptor(
                            l_atom
                        )
                    )
                    or
                    (
                        is_hbond_acceptor(
                            p_atom
                        )
                        and is_hbond_donor(
                            l_atom
                        )
                    )
                )
            )

            if hbond_possible:

                hydrogen_bonds.append(
                    {
                        "Protein Atom":
                            p_idx + 1,

                        "Ligand Atom":
                            l_idx + 1,

                        "Residue":
                            p_residue[
                                "residue"
                            ],

                        "Residue Number":
                            p_residue[
                                "residue_number"
                            ],

                        "Chain":
                            p_residue[
                                "chain"
                            ],

                        "Distance (Å)":
                            round(
                                distance,
                                3,
                            ),

                        "Type":
                            "Hydrogen Bond",
                    }
                )

            # -----------------------------------------
            # Hydrophobic contacts
            # -----------------------------------------

            if (
                distance <= hydrophobic_cutoff
                and classify_hydrophobic_atom(
                    p_atom
                )
                and classify_hydrophobic_atom(
                    l_atom
                )
            ):

                hydrophobic_contacts.append(
                    {
                        "Protein Atom":
                            p_idx + 1,

                        "Ligand Atom":
                            l_idx + 1,

                        "Residue":
                            p_residue[
                                "residue"
                            ],

                        "Residue Number":
                            p_residue[
                                "residue_number"
                            ],

                        "Chain":
                            p_residue[
                                "chain"
                            ],

                        "Distance (Å)":
                            round(
                                distance,
                                3,
                            ),

                        "Type":
                            "Hydrophobic",
                    }
                )

    return (
        contacts,
        hydrogen_bonds,
        hydrophobic_contacts,
    )


def summarize_residue_contacts(
    contacts
):
    """Group contacts by protein residue."""

    if not contacts:

        return pd.DataFrame()

    df = pd.DataFrame(
        contacts
    )

    summary = (
        df.groupby(
            [
                "Residue",
                "Residue Number",
                "Chain",
            ],
            dropna=False,
        )
        .agg(
            Contacts=(
                "Ligand Atom",
                "count",
            ),
            Minimum_Distance_A=(
                "Distance (Å)",
                "min",
            ),
        )
        .reset_index()
    )

    summary = summary.rename(
        columns={
            "Minimum_Distance_A":
                "Minimum Distance (Å)"
        }
    )

    summary[
        "Minimum Distance (Å)"
    ] = summary[
        "Minimum Distance (Å)"
    ].round(3)

    return summary.sort_values(
        "Minimum Distance (Å)"
    )


def calculate_ligand_centroid(
    ligand
):
    """Calculate ligand geometric centroid."""

    coords = []

    for atom in ligand.GetAtoms():

        try:

            coords.append(
                get_atom_coords(
                    ligand,
                    atom.GetIdx(),
                )
            )

        except Exception:
            pass

    if not coords:

        return None

    return np.mean(
        np.asarray(coords),
        axis=0,
    )


def calculate_pocket_radius(
    protein,
    ligand,
):
    """
    Calculate maximum distance from ligand centroid
    to protein atoms within the contact region.
    """

    centroid = (
        calculate_ligand_centroid(
            ligand
        )
    )

    if centroid is None:
        return np.nan

    distances = []

    for atom in protein.GetAtoms():

        try:

            coord = get_atom_coords(
                protein,
                atom.GetIdx(),
            )

            distance = np.linalg.norm(
                coord - centroid
            )

            distances.append(
                distance
            )

        except Exception:
            pass

    if not distances:
        return np.nan

    return float(
        min(
            max(distances),
            100.0,
        )
    )


def residue_key(row):
    """Generate readable residue identifier."""

    chain = (
        str(row.get("Chain", ""))
        if row.get("Chain", "") is not None
        else ""
    )

    residue = str(
        row.get(
            "Residue",
            "UNK"
        )
    )

    number = str(
        row.get(
            "Residue Number",
            ""
        )
    )

    if chain:

        return (
            f"{residue}{number}:{chain}"
        )

    return (
        f"{residue}{number}"
    )
# =====================================================
# MOLECULE BUILDER
# =====================================================

if MODULE == "Molecule Builder":

    st.header("🧪 Molecule Builder")

    tab_draw, tab_import, tab_history = st.tabs(
        [
            "Draw",
            "Import",
            "History"
        ]
    )



    with tab_draw:

        st.subheader("Ketcher Chemical Editor")

        default_smiles = (
            st.session_state.smiles
            if st.session_state.smiles
            else "CC(=O)OC1=CC=CC=C1C(=O)O"
        )

        smiles_from_ketcher = st_ketcher(
            value=default_smiles,
            height=600
        )

        if smiles_from_ketcher:

            st.session_state.smiles = smiles_from_ketcher

            mol = Chem.MolFromSmiles(
                smiles_from_ketcher
            )

            if mol:

                st.session_state.mol = mol

                st.success(
                    "Valid molecule detected."
                )

            else:

                st.error(
                    "Invalid structure."
                )



        st.divider()

        st.subheader("SMILES Input")

        smiles_text = st.text_area(
            "SMILES",
            value=st.session_state.smiles,
            height=120
        )

        if st.button(
            "Load SMILES"
        ):

            mol = Chem.MolFromSmiles(
                smiles_text
            )

            if mol:

                st.session_state.mol = mol
                st.session_state.smiles = smiles_text

                st.success(
                    "Loaded successfully."
                )

            else:

                st.error(
                    "Invalid SMILES."
                )



    with tab_import:

        st.subheader(
            "Import Molecular Data"
        )


        with st.expander(
            "Import InChI"
        ):

            inchi_text = st.text_area(
                "InChI String"
            )

            if st.button(
                "Convert InChI"
            ):

                try:

                    mol = Chem.MolFromInchi(
                        inchi_text
                    )

                    if mol:

                        st.session_state.mol = mol

                        st.session_state.smiles = (
                            Chem.MolToSmiles(mol)
                        )

                        st.success(
                            "Imported."
                        )

                    else:

                        st.error(
                            "Conversion failed."
                        )

                except Exception as err:

                    show_exception(err)



        with st.expander(
            "Upload MOL"
        ):

            mol_file = st.file_uploader(
                "MOL File",
                type=["mol"],
                key="mol_upload"
            )

            if mol_file:

                try:

                    text = mol_file.read() \
                        .decode()

                    mol = Chem.MolFromMolBlock(
                        text
                    )

                    if mol:

                        st.session_state.mol = mol

                        st.session_state.smiles = (
                            Chem.MolToSmiles(mol)
                        )

                        st.success(
                            "MOL loaded."
                        )

                except Exception as err:

                    show_exception(err)


        with st.expander(
            "Upload SDF"
        ):

            sdf_file = st.file_uploader(
                "SDF File",
                type=["sdf"],
                key="sdf_import"
            )

            if sdf_file:

                try:

                    tmp = tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".sdf"
                    )

                    tmp.write(
                        sdf_file.getvalue()
                    )

                    tmp.close()

                    supplier = Chem.SDMolSupplier(
                        tmp.name
                    )

                    molecules = [
                        m for m in supplier
                        if m
                    ]

                    os.remove(
                        tmp.name
                    )

                    if molecules:

                        selected = st.selectbox(
                            "Choose Molecule",
                            range(
                                len(molecules)
                            )
                        )

                        mol = molecules[
                            selected
                        ]

                        st.session_state.mol = mol

                        st.session_state.smiles = (
                            Chem.MolToSmiles(
                                mol
                            )
                        )

                except Exception as err:

                    show_exception(err)

        with st.expander(
            "Upload PDB"
        ):

            pdb_file = st.file_uploader(
                "Protein / Ligand PDB",
                type=["pdb"],
                key="pdb_import"
            )

            if pdb_file:

                try:

                    raw_pdb_text = (
                        uploaded_file.read().decode()
                    )

                    pdb_text, repair_report = (
                        clean_pdb_text(raw_pdb_text)
                    )

                    mol = Chem.MolFromPDBBlock(
                        pdb_text
                    )

                    if mol:

                        st.session_state.mol = mol

                        st.session_state.smiles = (
                            Chem.MolToSmiles(
                                mol
                            )
                        )

                        st.success(
                            "PDB imported."
                        )

                except Exception as err:

                    show_exception(err)




        if st.session_state.mol:

            st.divider()

            st.subheader(
                "2D Structure Preview"
            )

            image = Draw.MolToImage(
                st.session_state.mol,
                size=(700, 500)
            )

            st.image(
                image,
                use_container_width=True
            )




            st.subheader(
                "Quick Information"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Atoms",
                st.session_state.mol
                .GetNumAtoms()
            )

            c2.metric(
                "Heavy Atoms",
                st.session_state.mol
                .GetNumHeavyAtoms()
            )

            c3.metric(
                "Bonds",
                st.session_state.mol
                .GetNumBonds()
            )

# =====================================================
# MOLECULE HISTORY
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []


def add_to_history(mol, source="Unknown"):
    """Add a molecule to the session history."""
    if mol is None:
        return

    try:
        smiles = Chem.MolToSmiles(
            Chem.RemoveHs(mol)
        )

        # Avoid duplicate consecutive entries
        if st.session_state.history:
            if st.session_state.history[-1]["smiles"] == smiles:
                return

        st.session_state.history.append(
            {
                "time": datetime.now().strftime(
                    "%H:%M:%S"
                ),
                "source": source,
                "smiles": smiles,
            }
        )

    except Exception:
        pass


# =====================================================
# 3D MOLECULAR ENGINE
# =====================================================

if MODULE == "3D Viewer":

    st.header("🧬 3D Molecular Engine")

    mol = st.session_state.get("mol")

    if mol is None:
        st.warning(
            "Load or draw a molecule first in Molecule Builder."
        )
        st.stop()

    st.info(
        "Generate, optimize, compare and visualize "
        "molecular conformers using RDKit."
    )

    # -------------------------------------------------
    # Prepare molecule
    # -------------------------------------------------

    working_mol = Chem.Mol(mol)

    # Add explicit hydrogens for 3D generation
    if not any(
        atom.GetSymbol() == "H"
        for atom in working_mol.GetAtoms()
    ):
        working_mol = Chem.AddHs(working_mol)

    # -------------------------------------------------
    # Session state
    # -------------------------------------------------

    if "conformer_mol" not in st.session_state:
        st.session_state.conformer_mol = None

    if "conformer_energies" not in st.session_state:
        st.session_state.conformer_energies = []

    if "conformer_rmsd" not in st.session_state:
        st.session_state.conformer_rmsd = None

    if "3d_generated" not in st.session_state:
        st.session_state["3d_generated"] = False

    # -------------------------------------------------
    # Controls
    # -------------------------------------------------

    st.subheader("⚙️ Conformer Generation")

    col1, col2, col3 = st.columns(3)

    with col1:

        num_conformers = st.number_input(
            "Number of conformers",
            min_value=1,
            max_value=500,
            value=20,
            step=1,
            help=(
                "Number of 3D conformations to generate."
            ),
        )

        rms_prune = st.number_input(
            "RMS pruning threshold (Å)",
            min_value=0.0,
            max_value=5.0,
            value=0.5,
            step=0.1,
            format="%.2f",
            help=(
                "Conformers closer than this RMSD "
                "are removed."
            ),
        )

    with col2:

        random_seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2147483647,
            value=42,
            step=1,
        )

        max_attempts = st.number_input(
            "Maximum attempts",
            min_value=10,
            max_value=10000,
            value=1000,
            step=10,
        )

    with col3:

        use_random_coords = st.checkbox(
            "Use random initial coordinates",
            value=False,
        )

        enforce_chirality = st.checkbox(
            "Enforce chirality",
            value=True,
        )

        use_exp_torsion = st.checkbox(
            "Use experimental torsion preferences",
            value=True,
        )

    st.divider()

    # -------------------------------------------------
    # ETKDG options
    # -------------------------------------------------

    with st.expander(
        "🧮 Advanced ETKDGv3 Parameters",
        expanded=False,
    ):

        st.caption(
            "These parameters control RDKit's "
            "distance-geometry conformer generation."
        )

        et_col1, et_col2, et_col3 = st.columns(3)

        with et_col1:

            use_basic_knowledge = st.checkbox(
                "Use basic knowledge",
                value=True,
            )

            use_small_ring_torsions = st.checkbox(
                "Small ring torsions",
                value=True,
            )

            use_macrocycle_torsions = st.checkbox(
                "Macrocycle torsions",
                value=True,
            )

        with et_col2:

            use_symmetry_for_pruning = st.checkbox(
                "Symmetry-aware pruning",
                value=True,
            )

            only_heavy_atoms_for_rms = st.checkbox(
                "Heavy atoms for RMS pruning",
                value=True,
            )

        with et_col3:

            embed_timeout = st.number_input(
                "Embedding timeout (seconds)",
                min_value=0,
                max_value=3600,
                value=0,
                step=1,
                help=(
                    "0 means no timeout."
                ),
            )

    st.divider()

    # -------------------------------------------------
    # Force field
    # -------------------------------------------------

    st.subheader("⚡ Geometry Optimization")

    force_field = st.selectbox(
        "Force field",
        [
            "None",
            "MMFF94",
            "MMFF94s",
            "UFF",
        ],
        index=1,
    )

    optimization_steps = st.number_input(
        "Optimization iterations",
        min_value=1,
        max_value=10000,
        value=500,
        step=50,
    )

    optimize_all = st.checkbox(
        "Optimize all conformers",
        value=True,
        help=(
            "If disabled, only the lowest-energy "
            "conformer will be optimized."
        ),
    )

    # -------------------------------------------------
    # Generate button
    # -------------------------------------------------

    if st.button(
        "🚀 Generate 3D Conformers",
        type="primary",
        use_container_width=True,
    ):

        progress = st.progress(0)
        status = st.empty()

        try:

            status.info(
                "Preparing molecule..."
            )
            progress.progress(5)

            # -----------------------------------------
            # Fresh molecule
            # -----------------------------------------

            conf_mol = Chem.Mol(
                working_mol
            )

            # Remove existing conformers
            conf_mol.RemoveAllConformers()

            # -----------------------------------------
            # ETKDGv3
            # -----------------------------------------

            status.info(
                "Configuring ETKDGv3..."
            )

            params = AllChem.ETKDGv3()

            params.randomSeed = int(
                random_seed
            )

            params.pruneRmsThresh = float(
                rms_prune
            )

            params.useRandomCoords = bool(
                use_random_coords
            )

            params.enforceChirality = bool(
                enforce_chirality
            )

            params.useBasicKnowledge = bool(
                use_basic_knowledge
            )

            params.useSmallRingTorsions = bool(
                use_small_ring_torsions
            )

            params.useMacrocycleTorsions = bool(
                use_macrocycle_torsions
            )

            params.useSymmetryForPruning = bool(
                use_symmetry_for_pruning
            )

            params.onlyHeavyAtomsForRMS = bool(
                only_heavy_atoms_for_rms
            )

            # Some RDKit versions expose
            # experimental torsion settings.
            if hasattr(
                params,
                "useExpTorsionAnglePrefs"
            ):
                params.useExpTorsionAnglePrefs = bool(
                    use_exp_torsion
                )

            if hasattr(
                params,
                "timeout"
            ):
                params.timeout = int(
                    embed_timeout
                )

            if hasattr(
                params,
                "maxAttempts"
            ):
                params.maxAttempts = int(
                    max_attempts
                )

            progress.progress(15)

            # -----------------------------------------
            # Generate conformers
            # -----------------------------------------

            status.info(
                f"Generating up to "
                f"{num_conformers} conformers..."
            )

            conformer_ids = AllChem.EmbedMultipleConfs(
                conf_mol,
                numConfs=int(
                    num_conformers
                ),
                params=params,
            )

            conformer_ids = list(
                conformer_ids
            )

            if not conformer_ids:

                progress.empty()

                st.error(
                    "RDKit could not generate "
                    "a valid 3D conformer."
                )

                st.info(
                    "Try increasing the number of "
                    "attempts, disabling RMS pruning, "
                    "or enabling random coordinates."
                )

                st.stop()

            progress.progress(40)

            status.success(
                f"Generated {len(conformer_ids)} "
                f"conformer(s)."
            )

            # -----------------------------------------
            # Force-field optimization
            # -----------------------------------------

            energies = []

            if force_field == "None":

                energies = [
                    np.nan
                    for _ in conformer_ids
                ]

            else:

                if optimize_all:

                    optimize_ids = conformer_ids

                else:

                    optimize_ids = [
                        conformer_ids[0]
                    ]

                total = len(
                    optimize_ids
                )

                for index, conf_id in enumerate(
                    optimize_ids
                ):

                    try:

                        if force_field == "MMFF94":

                            props = AllChem.MMFFGetMoleculeProperties(
                                conf_mol,
                                mmffVariant="MMFF94",
                            )

                            if props is None:
                                raise RuntimeError(
                                    "MMFF94 parameters "
                                    "are unavailable."
                                )

                            ff = AllChem.MMFFGetMoleculeForceField(
                                conf_mol,
                                props,
                                confId=conf_id,
                            )

                        elif force_field == "MMFF94s":

                            props = AllChem.MMFFGetMoleculeProperties(
                                conf_mol,
                                mmffVariant="MMFF94s",
                            )

                            if props is None:
                                raise RuntimeError(
                                    "MMFF94s parameters "
                                    "are unavailable."
                                )

                            ff = AllChem.MMFFGetMoleculeForceField(
                                conf_mol,
                                props,
                                confId=conf_id,
                            )

                        elif force_field == "UFF":

                            ff = AllChem.UFFGetMoleculeForceField(
                                conf_mol,
                                confId=conf_id,
                            )

                        else:

                            ff = None

                        if ff is None:
                            energies.append(
                                np.nan
                            )

                        else:

                            ff.Initialize()

                            ff.Minimize(
                                maxIts=int(
                                    optimization_steps
                                )
                            )

                            energies.append(
                                float(
                                    ff.CalcEnergy()
                                )
                            )

                    except Exception:

                        energies.append(
                            np.nan
                        )

                    progress.progress(
                        40
                        + int(
                            45
                            * (
                                index + 1
                            )
                            / max(
                                total,
                                1
                            )
                        )
                    )

            # -----------------------------------------
            # If only one conformer was optimized,
            # calculate energies for all conformers
            # afterwards.
            # -----------------------------------------

            if (
                force_field != "None"
                and not optimize_all
            ):

                calculated_energies = []

                for conf_id in conformer_ids:

                    try:

                        if force_field.startswith(
                            "MMFF"
                        ):

                            variant = (
                                "MMFF94s"
                                if force_field
                                == "MMFF94s"
                                else "MMFF94"
                            )

                            props = (
                                AllChem
                                .MMFFGetMoleculeProperties(
                                    conf_mol,
                                    mmffVariant=variant,
                                )
                            )

                            ff = (
                                AllChem
                                .MMFFGetMoleculeForceField(
                                    conf_mol,
                                    props,
                                    confId=conf_id,
                                )
                            )

                        else:

                            ff = (
                                AllChem
                                .UFFGetMoleculeForceField(
                                    conf_mol,
                                    confId=conf_id,
                                )
                            )

                        calculated_energies.append(
                            float(
                                ff.CalcEnergy()
                            )
                        )

                    except Exception:

                        calculated_energies.append(
                            np.nan
                        )

                energies = calculated_energies

            progress.progress(90)

            # -----------------------------------------
            # Calculate pairwise RMSD
            # -----------------------------------------

            status.info(
                "Calculating conformer RMSD..."
            )

            n_conf = len(
                conformer_ids
            )

            rmsd_matrix = np.zeros(
                (
                    n_conf,
                    n_conf,
                ),
                dtype=float,
            )

            for i in range(n_conf):

                for j in range(
                    i + 1,
                    n_conf,
                ):

                    try:

                        rms = AllChem.GetConformerRMS(
                            conf_mol,
                            i,
                            j,
                            prealigned=False,
                        )

                    except Exception:

                        rms = np.nan

                    rmsd_matrix[i, j] = rms
                    rmsd_matrix[j, i] = rms

            progress.progress(100)

            # -----------------------------------------
            # Store results
            # -----------------------------------------

            st.session_state.conformer_mol = (
                conf_mol
            )

            st.session_state.conformer_energies = (
                energies
            )

            st.session_state.conformer_rmsd = (
                rmsd_matrix
            )

            st.session_state["3d_generated"] = True

            add_to_history(
                Chem.RemoveHs(conf_mol),
                source="3D Engine",
            )

            status.success(
                "3D conformer generation completed."
            )

        except Exception as err:

            progress.empty()

            show_exception(
                err
            )

    # =================================================
    # RESULTS
    # =================================================

    if (
        st.session_state.get(
            "3d_generated",
            False
        )
        and st.session_state.get(
            "conformer_mol"
        ) is not None
    ):

        conf_mol = (
            st.session_state.conformer_mol
        )

        energies = (
            st.session_state
            .conformer_energies
        )

        rmsd_matrix = (
            st.session_state
            .conformer_rmsd
        )

        st.divider()

        st.subheader(
            "📊 Conformer Results"
        )

        # ---------------------------------------------
        # Summary metrics
        # ---------------------------------------------

        valid_energies = [
            e
            for e in energies
            if np.isfinite(e)
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Conformers",
            conf_mol.GetNumConformers(),
        )

        c2.metric(
            "Atoms",
            conf_mol.GetNumAtoms(),
        )

        if valid_energies:

            lowest_energy = min(
                valid_energies
            )

            highest_energy = max(
                valid_energies
            )

            c3.metric(
                "Lowest Energy",
                f"{lowest_energy:.4f}",
            )

            c4.metric(
                "Energy Range",
                f"{highest_energy - lowest_energy:.4f}",
            )

        else:

            c3.metric(
                "Lowest Energy",
                "N/A",
            )

            c4.metric(
                "Energy Range",
                "N/A",
            )

        # ---------------------------------------------
        # Energy table
        # ---------------------------------------------

        st.subheader(
            "⚡ Conformer Energies"
        )

        energy_rows = []

        for index, energy in enumerate(
            energies
        ):

            if np.isfinite(energy):

                energy_rows.append(
                    {
                        "Conformer": index,
                        "Energy": energy,
                        "Relative Energy": (
                            energy
                            - min(
                                valid_energies
                            )
                            if valid_energies
                            else np.nan
                        ),
                    }
                )

            else:

                energy_rows.append(
                    {
                        "Conformer": index,
                        "Energy": np.nan,
                        "Relative Energy": np.nan,
                    }
                )

        energy_df = pd.DataFrame(
            energy_rows
        )

        st.dataframe(
            energy_df,
            use_container_width=True,
            hide_index=True,
        )

        # ---------------------------------------------
        # Conformer selector
        # ---------------------------------------------

        selected_conf = st.selectbox(
            "Select conformer to visualize",
            range(
                conf_mol.GetNumConformers()
            ),
            format_func=lambda x:
                f"Conformer {x}",
        )

        # ---------------------------------------------
        # 3D viewer controls
        # ---------------------------------------------

        st.subheader(
            "🔬 Interactive 3D Viewer"
        )

        view_col1, view_col2, view_col3 = (
            st.columns(3)
        )

        with view_col1:

            representation = st.selectbox(
                "Representation",
                [
                    "Stick",
                    "Ball & Stick",
                    "Sphere",
                    "Line",
                ],
            )

        with view_col2:

            color_scheme = st.selectbox(
                "Color scheme",
                [
                    "Element",
                    "Chain",
                    "Secondary Structure",
                ],
            )

        with view_col3:

            show_hydrogens = st.checkbox(
                "Show hydrogens",
                value=True,
            )

        # ---------------------------------------------
        # Build PDB representation
        # ---------------------------------------------

        try:

            selected_pdb = Chem.MolToPDBBlock(
                conf_mol,
                confId=int(
                    selected_conf
                ),
            )

            viewer = py3Dmol.view(
                width=1000,
                height=650,
            )

            viewer.addModel(
                selected_pdb,
                "pdb",
            )

            # -----------------------------------------
            # Representation
            # -----------------------------------------

            if representation == "Stick":

                viewer.setStyle(
                    {
                        "stick": {}
                    }
                )

            elif representation == "Ball & Stick":

                viewer.setStyle(
                    {
                        "stick": {},
                        "sphere": {
                            "scale": 0.30
                        },
                    }
                )

            elif representation == "Sphere":

                viewer.setStyle(
                    {
                        "sphere": {}
                    }
                )

            elif representation == "Line":

                viewer.setStyle(
                    {
                        "line": {}
                    }
                )

            # -----------------------------------------
            # Hydrogen visibility
            # -----------------------------------------

            if not show_hydrogens:

                viewer.setStyle(
                    {
                        "elem": "H"
                    },
                    {},
                )

            viewer.zoomTo()

            viewer.setBackgroundColor(
                DRACULA["background"]
            )

            showmol(
                viewer,
                height=650,
            )

        except Exception as err:

            show_exception(
                err
            )

        # ---------------------------------------------
        # RMSD matrix
        # ---------------------------------------------

        st.subheader(
            "📐 Pairwise RMSD Matrix"
        )

        if rmsd_matrix is not None:

            rmsd_df = pd.DataFrame(
                rmsd_matrix,
                index=[
                    f"C{i}"
                    for i in range(
                        len(rmsd_matrix)
                    )
                ],
                columns=[
                    f"C{i}"
                    for i in range(
                        len(rmsd_matrix)
                    )
                ],
            )

            st.dataframe(
                rmsd_df.style.format(
                    "{:.3f}"
                ),
                use_container_width=True,
            )

        # ---------------------------------------------
        # Lowest energy conformer
        # ---------------------------------------------

        if valid_energies:

            lowest_index = int(
                np.nanargmin(
                    np.array(
                        energies,
                        dtype=float,
                    )
                )
            )

            st.success(
                f"Lowest-energy conformer: "
                f"Conformer {lowest_index}"
                f" — "
                f"{energies[lowest_index]:.4f}"
            )

        # ---------------------------------------------
        # Molecular geometry
        # ---------------------------------------------

        st.subheader(
            "📏 Molecular Geometry"
        )

        geometry_rows = []

        conf = conf_mol.GetConformer(
            int(selected_conf)
        )

        for atom in conf_mol.GetAtoms():

            idx = atom.GetIdx()

            pos = conf.GetAtomPosition(
                idx
            )

            geometry_rows.append(
                {
                    "Atom": idx,
                    "Element": atom.GetSymbol(),
                    "X (Å)": pos.x,
                    "Y (Å)": pos.y,
                    "Z (Å)": pos.z,
                }
            )

        geometry_df = pd.DataFrame(
            geometry_rows
        )

        st.dataframe(
            geometry_df,
            use_container_width=True,
            hide_index=True,
        )









# =====================================================
# DESCRIPTOR ENGINE
# =====================================================

if MODULE == "Descriptors":

    st.header("📊 Molecular Descriptor Engine")

    mol = st.session_state.get("mol")

    if mol is None:
        st.warning(
            "Load or draw a molecule first in Molecule Builder."
        )
        st.stop()

    # -------------------------------------------------
    # Work with hydrogen-stripped molecule for most
    # descriptors while preserving the original molecule
    # -------------------------------------------------

    descriptor_mol = Chem.RemoveHs(
        Chem.Mol(mol)
    )

    st.info(
        "RDKit molecular descriptors, physicochemical "
        "properties, structural statistics and fingerprints."
    )

    # -------------------------------------------------
    # Basic identity
    # -------------------------------------------------

    st.subheader("🧬 Molecular Identity")

    try:
        canonical_smiles = Chem.MolToSmiles(
            descriptor_mol,
            canonical=True,
        )
    except Exception:
        canonical_smiles = "Unavailable"

    try:
        isomeric_smiles = Chem.MolToSmiles(
            descriptor_mol,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        isomeric_smiles = "Unavailable"

    try:
        formula = rdMolDescriptors.CalcMolFormula(
            descriptor_mol
        )
    except Exception:
        formula = "Unavailable"

    try:
        mol_weight = Descriptors.MolWt(
            descriptor_mol
        )
    except Exception:
        mol_weight = np.nan

    try:
        exact_mass = Descriptors.ExactMolWt(
            descriptor_mol
        )
    except Exception:
        exact_mass = np.nan

    try:
        heavy_atom_count = descriptor_mol.GetNumHeavyAtoms()
    except Exception:
        heavy_atom_count = 0

    try:
        atom_count = descriptor_mol.GetNumAtoms()
    except Exception:
        atom_count = 0

    try:
        bond_count = descriptor_mol.GetNumBonds()
    except Exception:
        bond_count = 0

    id_col1, id_col2, id_col3, id_col4 = st.columns(4)

    id_col1.metric(
        "Atoms",
        atom_count,
    )

    id_col2.metric(
        "Heavy Atoms",
        heavy_atom_count,
    )

    id_col3.metric(
        "Bonds",
        bond_count,
    )

    id_col4.metric(
        "Molecular Weight",
        f"{mol_weight:.4f} Da"
        if np.isfinite(mol_weight)
        else "N/A",
    )

    st.text_input(
        "Molecular Formula",
        value=formula,
        disabled=True,
    )

    st.text_area(
        "Canonical SMILES",
        value=canonical_smiles,
        height=80,
        disabled=True,
    )

    st.text_area(
        "Isomeric SMILES",
        value=isomeric_smiles,
        height=80,
        disabled=True,
    )

    # -------------------------------------------------
    # IUPAC / PubChem information
    # -------------------------------------------------

    with st.expander(
        "🌐 Chemical Name"
    ):

        if st.button(
            "Fetch IUPAC Name",
            key="descriptor_iupac",
        ):

            with st.spinner(
                "Querying PubChem..."
            ):

                iupac_name = fetch_pubchem_name(
                    canonical_smiles
                )

            st.session_state[
                "descriptor_iupac_name"
            ] = iupac_name

        st.text_input(
            "IUPAC Name",
            value=st.session_state.get(
                "descriptor_iupac_name",
                "Not queried",
            ),
            disabled=True,
        )

    st.divider()

    # =================================================
    # LIPINSKI / DRUG-LIKE PROPERTIES
    # =================================================

    st.subheader(
        "💊 Lipinski / Drug-Likeness Properties"
    )

    lipinski_data = {}

    try:
        lipinski_data[
            "Molecular Weight"
        ] = Descriptors.MolWt(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "Molecular Weight"
        ] = np.nan

    try:
        lipinski_data[
            "LogP"
        ] = Crippen.MolLogP(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "LogP"
        ] = np.nan

    try:
        lipinski_data[
            "H-Bond Donors"
        ] = Lipinski.NumHDonors(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "H-Bond Donors"
        ] = np.nan

    try:
        lipinski_data[
            "H-Bond Acceptors"
        ] = Lipinski.NumHAcceptors(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "H-Bond Acceptors"
        ] = np.nan

    try:
        lipinski_data[
            "Rotatable Bonds"
        ] = Lipinski.NumRotatableBonds(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "Rotatable Bonds"
        ] = np.nan

    try:
        lipinski_data[
            "Ring Count"
        ] = Lipinski.RingCount(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "Ring Count"
        ] = np.nan

    try:
        lipinski_data[
            "Formal Charge"
        ] = Chem.GetFormalCharge(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "Formal Charge"
        ] = np.nan

    try:
        lipinski_data[
            "TPSA"
        ] = rdMolDescriptors.CalcTPSA(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "TPSA"
        ] = np.nan

    try:
        lipinski_data[
            "Molar Refractivity"
        ] = Crippen.MolMR(
            descriptor_mol
        )
    except Exception:
        lipinski_data[
            "Molar Refractivity"
        ] = np.nan

    lip_col1, lip_col2, lip_col3, lip_col4 = (
        st.columns(4)
    )

    lip_col1.metric(
        "LogP",
        f"{lipinski_data['LogP']:.3f}"
        if np.isfinite(
            lipinski_data["LogP"]
        )
        else "N/A",
    )

    lip_col2.metric(
        "TPSA",
        f"{lipinski_data['TPSA']:.2f} Å²"
        if np.isfinite(
            lipinski_data["TPSA"]
        )
        else "N/A",
    )

    lip_col3.metric(
        "HBD",
        str(
            lipinski_data[
                "H-Bond Donors"
            ]
        ),
    )

    lip_col4.metric(
        "HBA",
        str(
            lipinski_data[
                "H-Bond Acceptors"
            ]
        ),
    )

    lip_df = pd.DataFrame(
        [
            {
                "Property": key,
                "Value": value,
            }
            for key, value
            in lipinski_data.items()
        ]
    )

    st.dataframe(
        lip_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # QED
    # =================================================

    st.subheader(
        "⭐ Quantitative Estimate of Drug-likeness"
    )

    try:

        qed_value = QED.qed(
            descriptor_mol
        )

        qed_score = float(
            qed_value
        )

        st.metric(
            "QED Score",
            f"{qed_score:.4f}",
        )

        if qed_score >= 0.67:

            st.success(
                "High predicted drug-likeness."
            )

        elif qed_score >= 0.34:

            st.warning(
                "Moderate predicted drug-likeness."
            )

        else:

            st.error(
                "Low predicted drug-likeness."
            )

    except Exception as err:

        st.error(
            f"QED calculation failed: {err}"
        )

    # =================================================
    # STRUCTURAL PROPERTIES
    # =================================================

    st.divider()

    st.subheader(
        "🔬 Structural Properties"
    )

    structural_data = {}

    descriptor_functions = {

        "Heavy Atom Count":
            lambda m:
                m.GetNumHeavyAtoms(),

        "Total Atom Count":
            lambda m:
                m.GetNumAtoms(),

        "Bond Count":
            lambda m:
                m.GetNumBonds(),

        "Ring Count":
            lambda m:
                Lipinski.RingCount(m),

        "Aromatic Ring Count":
            lambda m:
                Lipinski.NumAromaticRings(m),

        "Aliphatic Ring Count":
            lambda m:
                Lipinski.NumAliphaticRings(m),

        "Saturated Ring Count":
            lambda m:
                Lipinski.NumSaturatedRings(m),

        "Heterocycle Count":
            lambda m:
                Lipinski.NumHeterocycles(m),

        "Heteroatom Count":
            lambda m:
                Lipinski.NumHeteroatoms(m),

        "Rotatable Bond Count":
            lambda m:
                Lipinski.NumRotatableBonds(m),

        "Fraction Csp3":
            lambda m:
                rdMolDescriptors.CalcFractionCSP3(m),

        "Labute ASA":
            lambda m:
                rdMolDescriptors.CalcLabuteASA(m),

        "Topological Polar Surface Area":
            lambda m:
                rdMolDescriptors.CalcTPSA(m),

        "NHOH Count":
            lambda m:
                Lipinski.NHOHCount(m),

        "NO Count":
            lambda m:
                Lipinski.NOCount(m),

    }

    for name, function in (
        descriptor_functions.items()
    ):

        try:

            structural_data[name] = (
                function(
                    descriptor_mol
                )
            )

        except Exception:

            structural_data[name] = np.nan

    structural_df = pd.DataFrame(
        [
            {
                "Descriptor": key,
                "Value": value,
            }
            for key, value
            in structural_data.items()
        ]
    )

    st.dataframe(
        structural_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # ADVANCED RDKit DESCRIPTORS
    # =================================================

    st.divider()

    st.subheader(
        "🧮 Advanced RDKit Descriptors"
    )

    advanced_descriptors = {

        "Exact Molecular Weight":
            Descriptors.ExactMolWt,

        "Average Molecular Weight":
            Descriptors.MolWt,

        "LogP":
            Crippen.MolLogP,

        "Molar Refractivity":
            Crippen.MolMR,

        "TPSA":
            rdMolDescriptors.CalcTPSA,

        "Fraction Csp3":
            rdMolDescriptors.CalcFractionCSP3,

        "Heavy Atom Count":
            Descriptors.HeavyAtomCount,

        "Heavy Atom Molecular Weight":
            Descriptors.HeavyAtomMolWt,

        "Num Heteroatoms":
            Descriptors.NumHAcceptors,

        "Num Valence Electrons":
            Descriptors.NumValenceElectrons,

        "Num Radicals":
            Descriptors.NumRadicalElectrons,

        "Num Rotatable Bonds":
            Descriptors.NumRotatableBonds,

        "Num Aromatic Rings":
            Descriptors.NumAromaticRings,

        "Num Saturated Rings":
            Descriptors.NumSaturatedRings,

        "Num Aliphatic Rings":
            Descriptors.NumAliphaticRings,

        "Num Heterocycles":
            Descriptors.NumHeterocycles,

        "Num Amide Bonds":
            Descriptors.NumAmideBonds,

        "Num H-Bond Donors":
            Descriptors.NumHDonors,

        "Num H-Bond Acceptors":
            Descriptors.NumHAcceptors,

        "Balaban J":
            Descriptors.BalabanJ,

        "Bertz CT":
            Descriptors.BertzCT,

        "Chi0":
            Descriptors.Chi0,

        "Chi1":
            Descriptors.Chi1,

        "Chi2n":
            Descriptors.Chi2n,

        "Chi3n":
            Descriptors.Chi3n,

        "Chi4n":
            Descriptors.Chi4n,

        "HallKierAlpha":
            Descriptors.HallKierAlpha,

        "Kappa1":
            Descriptors.Kappa1,

        "Kappa2":
            Descriptors.Kappa2,

        "Kappa3":
            Descriptors.Kappa3,

        "Max Abs Partial Charge":
            Descriptors.MaxAbsPartialCharge,

        "Max Partial Charge":
            Descriptors.MaxPartialCharge,

        "Min Abs Partial Charge":
            Descriptors.MinAbsPartialCharge,

        "Min Partial Charge":
            Descriptors.MinPartialCharge,

        "Max E-State Index":
            Descriptors.MaxEStateIndex,

        "Min E-State Index":
            Descriptors.MinEStateIndex,

        "Max E-State Atom Type":
            Descriptors.MaxAbsEStateIndex,

        "Min E-State Atom Type":
            Descriptors.MinAbsEStateIndex,

    }

    advanced_rows = []

    for name, function in (
        advanced_descriptors.items()
    ):

        try:

            value = function(
                descriptor_mol
            )

            advanced_rows.append(
                {
                    "Descriptor": name,
                    "Value": value,
                }
            )

        except Exception as err:

            advanced_rows.append(
                {
                    "Descriptor": name,
                    "Value": np.nan,
                }
            )

    advanced_df = pd.DataFrame(
        advanced_rows
    )

    st.dataframe(
        advanced_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # ALL AVAILABLE RDKit DESCRIPTORS
    # =================================================

    with st.expander(
        "🧪 All Available RDKit Descriptors"
    ):

        all_descriptor_rows = []

        try:

            descriptor_list = (
                Descriptors.descList
            )

            for name, function in (
                descriptor_list
            ):

                try:

                    value = function(
                        descriptor_mol
                    )

                except Exception:

                    value = np.nan

                all_descriptor_rows.append(
                    {
                        "Descriptor": name,
                        "Value": value,
                    }
                )

            all_descriptor_df = pd.DataFrame(
                all_descriptor_rows
            )

            st.dataframe(
                all_descriptor_df,
                use_container_width=True,
                hide_index=True,
            )

        except Exception as err:

            st.error(
                f"Descriptor enumeration failed: {err}"
            )

    # =================================================
    # ATOMIC COMPOSITION
    # =================================================

    st.divider()

    st.subheader(
        "⚛️ Atomic Composition"
    )

    element_counts = {}

    for atom in descriptor_mol.GetAtoms():

        element = atom.GetSymbol()

        element_counts[element] = (
            element_counts.get(
                element,
                0
            ) + 1
        )

    composition_rows = []

    total_atoms = sum(
        element_counts.values()
    )

    for element, count in sorted(
        element_counts.items()
    ):

        percentage = (
            100.0 * count / total_atoms
            if total_atoms
            else 0
        )

        composition_rows.append(
            {
                "Element": element,
                "Count": count,
                "Percentage": percentage,
            }
        )

    composition_df = pd.DataFrame(
        composition_rows
    )

    st.dataframe(
        composition_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # ATOM DETAILS
    # =================================================

    with st.expander(
        "🔎 Detailed Atom Information"
    ):

        atom_rows = []

        for atom in descriptor_mol.GetAtoms():

            atom_rows.append(
                {
                    "Index":
                        atom.GetIdx(),

                    "Element":
                        atom.GetSymbol(),

                    "Atomic Number":
                        atom.GetAtomicNum(),

                    "Formal Charge":
                        atom.GetFormalCharge(),

                    "Degree":
                        atom.GetDegree(),

                    "Total Degree":
                        atom.GetTotalDegree(),

                    "Explicit H":
                        atom.GetNumExplicitHs(),

                    "Implicit H":
                        atom.GetNumImplicitHs(),

                    "Total H":
                        atom.GetTotalNumHs(),

                    "Aromatic":
                        atom.GetIsAromatic(),

                    "Hybridization":
                        str(
                            atom.GetHybridization()
                        ),

                    "Chiral Tag":
                        str(
                            atom.GetChiralTag()
                        ),

                    "Isotope":
                        atom.GetIsotope(),

                }
            )

        atom_df = pd.DataFrame(
            atom_rows
        )

        st.dataframe(
            atom_df,
            use_container_width=True,
            hide_index=True,
        )

    # =================================================
    # BOND DETAILS
    # =================================================

    with st.expander(
        "🔗 Detailed Bond Information"
    ):

        bond_rows = []

        for bond in descriptor_mol.GetBonds():

            bond_rows.append(
                {
                    "Index":
                        bond.GetIdx(),

                    "Begin Atom":
                        bond.GetBeginAtomIdx(),

                    "End Atom":
                        bond.GetEndAtomIdx(),

                    "Type":
                        str(
                            bond.GetBondType()
                        ),

                    "Order":
                        float(
                            bond.GetBondTypeAsDouble()
                        ),

                    "Aromatic":
                        bond.GetIsAromatic(),

                    "Conjugated":
                        bond.GetIsConjugated(),

                    "Stereo":
                        str(
                            bond.GetStereo()
                        ),

                }
            )

        bond_df = pd.DataFrame(
            bond_rows
        )

        st.dataframe(
            bond_df,
            use_container_width=True,
            hide_index=True,
        )

    # =================================================
    # FINGERPRINTS
    # =================================================

    st.divider()

    st.subheader(
        "🧬 Molecular Fingerprints"
    )

    fingerprint_type = st.selectbox(
        "Fingerprint type",
        [
            "Morgan / Circular",
            "RDKit",
            "MACCS",
        ],
    )

    fingerprint_bits = st.number_input(
        "Fingerprint bits",
        min_value=64,
        max_value=8192,
        value=2048,
        step=64,
    )

    fingerprint_radius = st.number_input(
        "Morgan radius",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
    )

    try:

        if fingerprint_type == (
            "Morgan / Circular"
        ):

            fingerprint = (
                AllChem.GetMorganFingerprintAsBitVect(
                    descriptor_mol,
                    radius=int(
                        fingerprint_radius
                    ),
                    nBits=int(
                        fingerprint_bits
                    ),
                )
            )

        elif fingerprint_type == "RDKit":

            fingerprint = (
                Chem.RDKFingerprint(
                    descriptor_mol,
                    fpSize=int(
                        fingerprint_bits
                    ),
                )
            )

        else:

            fingerprint = MACCSkeys.GenMACCSKeys(
                descriptor_mol
            )

        bit_string = fingerprint.ToBitString()

        on_bits = list(
            fingerprint.GetOnBits()
        )

        fp_col1, fp_col2, fp_col3 = (
            st.columns(3)
        )

        fp_col1.metric(
            "Fingerprint Length",
            len(bit_string),
        )

        fp_col2.metric(
            "Active Bits",
            len(on_bits),
        )

        fp_col3.metric(
            "Density",
            f"{fingerprint.GetNumOnBits() / fingerprint.GetNumBits():.4f}",
        )

        with st.expander(
            "Fingerprint Bit String"
        ):

            st.code(
                bit_string
            )

        with st.expander(
            "Active Bit Indices"
        ):

            st.write(
                on_bits
            )

    except Exception as err:

        st.error(
            f"Fingerprint calculation failed: {err}"
        )

    # =================================================
    # DESCRIPTOR EXPORT
    # =================================================

    st.divider()

    st.subheader(
        "💾 Descriptor Export"
    )

    export_rows = []

    # Combine descriptor collections
    for name, value in lipinski_data.items():

        export_rows.append(
            {
                "Descriptor": name,
                "Value": value,
            }
        )

    for name, value in structural_data.items():

        if name not in lipinski_data:

            export_rows.append(
                {
                    "Descriptor": name,
                    "Value": value,
                }
            )

    export_df = pd.DataFrame(
        export_rows
    )

    csv_data = export_df.to_csv(
        index=False
    )

    st.download_button(
        "⬇️ Download Descriptor CSV",
        data=csv_data,
        file_name="molecular_descriptors.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # -------------------------------------------------
    # JSON export
    # -------------------------------------------------

    descriptor_json = json.dumps(
        {
            "formula": formula,
            "canonical_smiles":
                canonical_smiles,
            "isomeric_smiles":
                isomeric_smiles,
            "molecular_weight":
                float(mol_weight)
                if np.isfinite(mol_weight)
                else None,
            "exact_mass":
                float(exact_mass)
                if np.isfinite(exact_mass)
                else None,
            "lipinski":
                lipinski_data,
            "structural":
                structural_data,
        },
        indent=2,
        default=str,
    )

    st.download_button(
        "⬇️ Download Descriptor JSON",
        data=descriptor_json,
        file_name="molecular_descriptors.json",
        mime="application/json",
        use_container_width=True,
    )






# =====================================================
# DRUG DISCOVERY ENGINE
# =====================================================

if MODULE == "Drug Discovery":

    st.header("💊 Drug Discovery Engine")

    mol = st.session_state.get("mol")

    if mol is None:
        st.warning(
            "Load or draw a molecule first in Molecule Builder."
        )
        st.stop()

    drug_mol = Chem.RemoveHs(
        Chem.Mol(mol)
    )

    st.info(
        "Drug-likeness, physicochemical rules, "
        "structural alerts and medicinal-chemistry analysis."
    )

    # =================================================
    # CORE PROPERTIES
    # =================================================

    st.subheader("🧬 Core Drug-Discovery Properties")

    try:
        mw = float(
            Descriptors.MolWt(drug_mol)
        )
    except Exception:
        mw = np.nan

    try:
        logp = float(
            Crippen.MolLogP(drug_mol)
        )
    except Exception:
        logp = np.nan

    try:
        tpsa = float(
            rdMolDescriptors.CalcTPSA(
                drug_mol
            )
        )
    except Exception:
        tpsa = np.nan

    try:
        hbd = int(
            Lipinski.NumHDonors(
                drug_mol
            )
        )
    except Exception:
        hbd = 0

    try:
        hba = int(
            Lipinski.NumHAcceptors(
                drug_mol
            )
        )
    except Exception:
        hba = 0

    try:
        rotatable = int(
            Lipinski.NumRotatableBonds(
                drug_mol
            )
        )
    except Exception:
        rotatable = 0

    try:
        rings = int(
            Lipinski.RingCount(
                drug_mol
            )
        )
    except Exception:
        rings = 0

    try:
        heavy_atoms = int(
            drug_mol.GetNumHeavyAtoms()
        )
    except Exception:
        heavy_atoms = 0

    try:
        fraction_csp3 = float(
            rdMolDescriptors.CalcFractionCSP3(
                drug_mol
            )
        )
    except Exception:
        fraction_csp3 = np.nan

    try:
        formal_charge = int(
            Chem.GetFormalCharge(
                drug_mol
            )
        )
    except Exception:
        formal_charge = 0

    p1, p2, p3, p4, p5 = st.columns(5)

    p1.metric(
        "MW",
        f"{mw:.2f} Da"
        if np.isfinite(mw)
        else "N/A",
    )

    p2.metric(
        "LogP",
        f"{logp:.2f}"
        if np.isfinite(logp)
        else "N/A",
    )

    p3.metric(
        "TPSA",
        f"{tpsa:.2f} Å²"
        if np.isfinite(tpsa)
        else "N/A",
    )

    p4.metric(
        "HBD / HBA",
        f"{hbd} / {hba}",
    )

    p5.metric(
        "Rotatable Bonds",
        rotatable,
    )

    # =================================================
    # HELPER FUNCTIONS
    # =================================================

    def rule_result(
        passed,
        name,
        description,
        criteria,
    ):
        return {
            "Rule": name,
            "Status": "PASS" if passed else "FAIL",
            "Description": description,
            "Criteria": criteria,
        }


    def render_rule_table(
        results,
        title,
    ):

        st.subheader(title)

        df = pd.DataFrame(results)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

        passed = sum(
            x["Status"] == "PASS"
            for x in results
        )

        total = len(results)

        if passed == total:

            st.success(
                f"All {total} criteria passed."
            )

        elif passed >= total * 0.5:

            st.warning(
                f"{passed}/{total} criteria passed."
            )

        else:

            st.error(
                f"Only {passed}/{total} criteria passed."
            )

        return passed, total


    # =================================================
    # LIPINSKI RULE OF FIVE
    # =================================================

    st.divider()

    lipinski_results = [

        rule_result(
            mw <= 500,
            "Molecular Weight",
            "Molecular mass should generally be ≤ 500 Da.",
            "MW ≤ 500 Da",
        ),

        rule_result(
            logp <= 5,
            "LogP",
            "Octanol/water partition coefficient.",
            "LogP ≤ 5",
        ),

        rule_result(
            hbd <= 5,
            "H-Bond Donors",
            "Hydrogen-bond donor count.",
            "HBD ≤ 5",
        ),

        rule_result(
            hba <= 10,
            "H-Bond Acceptors",
            "Hydrogen-bond acceptor count.",
            "HBA ≤ 10",
        ),

    ]

    lipinski_pass, lipinski_total = (
        render_rule_table(
            lipinski_results,
            "📋 Lipinski Rule of Five",
        )
    )

    if lipinski_pass == lipinski_total:

        st.success(
            "Molecule satisfies the classical "
            "Lipinski Rule of Five."
        )

    else:

        violations = [
            x["Rule"]
            for x in lipinski_results
            if x["Status"] == "FAIL"
        ]

        st.warning(
            "Lipinski violations: "
            + ", ".join(violations)
        )

    # =================================================
    # VEBER RULE
    # =================================================

    st.divider()

    veber_results = [

        rule_result(
            rotatable <= 10,
            "Rotatable Bonds",
            "Flexible bonds should generally be limited.",
            "Rotatable bonds ≤ 10",
        ),

        rule_result(
            tpsa <= 140,
            "TPSA",
            "Topological polar surface area.",
            "TPSA ≤ 140 Å²",
        ),

    ]

    render_rule_table(
        veber_results,
        "🔵 Veber Rule",
    )

    # =================================================
    # GHOSE RULE
    # =================================================

    st.divider()

    ghose_results = [

        rule_result(
            np.isfinite(mw)
            and 160 <= mw <= 480,
            "Molecular Weight",
            "Ghose range for molecular weight.",
            "160 ≤ MW ≤ 480 Da",
        ),

        rule_result(
            np.isfinite(logp)
            and -0.4 <= logp <= 5.6,
            "LogP",
            "Ghose range for calculated LogP.",
            "-0.4 ≤ LogP ≤ 5.6",
        ),

        rule_result(
            np.isfinite(
                Descriptors.MolMR(
                    drug_mol
                )
            )
            and 40 <= Descriptors.MolMR(
                drug_mol
            ) <= 130,
            "Molar Refractivity",
            "Ghose range for molar refractivity.",
            "40 ≤ MR ≤ 130",
        ),

        rule_result(
            20 <= heavy_atoms <= 70,
            "Heavy Atoms",
            "Approximate Ghose atom-count range.",
            "20 ≤ heavy atoms ≤ 70",
        ),

    ]

    render_rule_table(
        ghose_results,
        "🟣 Ghose Filter",
    )

    # =================================================
    # EGAN RULE
    # =================================================

    st.divider()

    # Egan model:
    #
    # LogP ≤ 5.88
    # TPSA ≤ 131.6
    #
    # These are commonly used simple Egan
    # physicochemical limits.

    egan_results = [

        rule_result(
            np.isfinite(logp)
            and logp <= 5.88,
            "LogP",
            "Calculated octanol/water partition coefficient.",
            "LogP ≤ 5.88",
        ),

        rule_result(
            np.isfinite(tpsa)
            and tpsa <= 131.6,
            "TPSA",
            "Topological polar surface area.",
            "TPSA ≤ 131.6 Å²",
        ),

    ]

    render_rule_table(
        egan_results,
        "🟠 Egan Filter",
    )

    # =================================================
    # MUEGGE RULE
    # =================================================

    st.divider()

    muegge_results = [

        rule_result(
            np.isfinite(mw)
            and 200 <= mw <= 600,
            "Molecular Weight",
            "Muegge molecular-weight range.",
            "200 ≤ MW ≤ 600 Da",
        ),

        rule_result(
            np.isfinite(logp)
            and logp > -2
            and logp < 5,
            "LogP",
            "Muegge lipophilicity range.",
            "-2 < LogP < 5",
        ),

        rule_result(
            np.isfinite(tpsa)
            and tpsa <= 150,
            "TPSA",
            "Muegge polar-surface-area limit.",
            "TPSA ≤ 150 Å²",
        ),

        rule_result(
            hbd <= 5,
            "H-Bond Donors",
            "Hydrogen-bond donor limit.",
            "HBD ≤ 5",
        ),

        rule_result(
            hba <= 10,
            "H-Bond Acceptors",
            "Hydrogen-bond acceptor limit.",
            "HBA ≤ 10",
        ),

        rule_result(
            rotatable <= 15,
            "Rotatable Bonds",
            "Flexibility criterion.",
            "Rotatable bonds ≤ 15",
        ),

        rule_result(
            rings <= 7,
            "Ring Count",
            "Ring-count criterion.",
            "Rings ≤ 7",
        ),

    ]

    render_rule_table(
        muegge_results,
        "🟡 Muegge Filter",
    )

    # =================================================
    # RULE OF THREE
    # =================================================

    st.divider()

    rule_three_results = [

        rule_result(
            np.isfinite(mw)
            and mw <= 300,
            "Molecular Weight",
            "Fragment-like molecular weight.",
            "MW ≤ 300 Da",
        ),

        rule_result(
            np.isfinite(logp)
            and logp <= 3,
            "LogP",
            "Fragment-like lipophilicity.",
            "LogP ≤ 3",
        ),

        rule_result(
            hbd <= 3,
            "H-Bond Donors",
            "Fragment-like donor count.",
            "HBD ≤ 3",
        ),

        rule_result(
            hba <= 3,
            "H-Bond Acceptors",
            "Fragment-like acceptor count.",
            "HBA ≤ 3",
        ),

        rule_result(
            rotatable <= 3,
            "Rotatable Bonds",
            "Fragment-like flexibility.",
            "Rotatable bonds ≤ 3",
        ),

    ]

    render_rule_table(
        rule_three_results,
        "🧩 Rule of Three",
    )

    # =================================================
    # QED
    # =================================================

    st.divider()

    st.subheader(
        "⭐ Quantitative Estimate of Drug-likeness"
    )

    try:

        qed_score = float(
            QED.qed(
                drug_mol
            )
        )

        q1, q2, q3 = st.columns(3)

        q1.metric(
            "QED",
            f"{qed_score:.4f}",
        )

        q2.metric(
            "Drug-likeness %",
            f"{qed_score * 100:.1f}%",
        )

        if qed_score >= 0.67:

            interpretation = "High"

        elif qed_score >= 0.34:

            interpretation = "Moderate"

        else:

            interpretation = "Low"

        q3.metric(
            "Interpretation",
            interpretation,
        )

        st.progress(
            min(
                max(
                    qed_score,
                    0.0
                ),
                1.0
            )
        )

    except Exception as err:

        st.error(
            f"QED calculation failed: {err}"
        )

        qed_score = np.nan

    # =================================================
    # ESOL
    # =================================================

    st.divider()

    st.subheader(
        "💧 ESOL — Estimated Solubility"
    )

    try:

        # Delaney ESOL implementation
        #
        # logS =
        # 0.16
        # - 1.5 logP
        # - 0.01(MW - 40)
        # + 0.066 RB
        # + 0.066 AP

        # RDKit does not expose a universal
        # Descriptors.ESOL API across versions,
        # therefore calculate the classical
        # Delaney estimate explicitly.

        rot_bonds = float(
            Lipinski.NumRotatableBonds(
                drug_mol
            )
        )

        heavy = float(
            drug_mol.GetNumHeavyAtoms()
        )

        aromatic_atoms = sum(
            atom.GetIsAromatic()
            for atom in drug_mol.GetAtoms()
        )

        aromatic_proportion = (
            aromatic_atoms / heavy
            if heavy > 0
            else 0.0
        )

        esol_log_s = (
            0.16
            - 1.5 * logp
            - 0.01 * (mw - 40)
            + 0.066 * rot_bonds
            + 0.066 * aromatic_proportion
        )

        e1, e2 = st.columns(2)

        e1.metric(
            "Estimated logS",
            f"{esol_log_s:.3f}",
        )

        e2.metric(
            "Estimated Solubility",
            f"{10 ** esol_log_s:.3e} M",
        )

        st.caption(
            "ESOL is an empirical estimate and should "
            "not be treated as an experimental solubility measurement."
        )

    except Exception as err:

        st.error(
            f"ESOL calculation failed: {err}"
        )

        esol_log_s = np.nan

    # =================================================
    # PAINS
    # =================================================

    st.divider()

    st.subheader(
        "🚨 PAINS Analysis"
    )

    try:

        pains_matches = (
            PAINS_CATALOG.GetMatches(
                drug_mol
            )
        )

        pains_matches = list(
            pains_matches
        )

        if len(pains_matches) == 0:

            st.success(
                "No PAINS alerts detected."
            )

            pains_status = "PASS"

        else:

            st.error(
                f"{len(pains_matches)} PAINS alert(s) detected."
            )

            pains_status = "ALERT"

            pains_rows = []

            for match in pains_matches:

                try:

                    description = (
                        match.GetDescription()
                    )

                except Exception:

                    description = "PAINS alert"

                pains_rows.append(
                    {
                        "Alert":
                            description,
                    }
                )

            pains_df = pd.DataFrame(
                pains_rows
            )

            st.dataframe(
                pains_df,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as err:

        pains_status = "ERROR"

        st.warning(
            f"PAINS analysis failed: {err}"
        )

    # =================================================
    # STRUCTURAL ALERTS
    # =================================================

    st.divider()

    st.subheader(
        "⚠️ Structural Alert Analysis"
    )

    st.caption(
        "RDKit installations can contain different "
        "built-in filter catalogs. Available catalogs "
        "are detected automatically."
    )

    structural_alert_results = []

    try:

        catalog_params = (
            FilterCatalog.FilterCatalogParams()
        )

        available_catalogs = []

        # -------------------------------------------------
        # Try common RDKit catalogs
        # -------------------------------------------------

        catalog_names = [
            (
                "BRENK",
                getattr(
                    FilterCatalog.FilterCatalogParams.FilterCatalogs,
                    "BRENK",
                    None,
                ),
            ),
            (
                "NIH",
                getattr(
                    FilterCatalog.FilterCatalogParams.FilterCatalogs,
                    "NIH",
                    None,
                ),
            ),
            (
                "ZINC",
                getattr(
                    FilterCatalog.FilterCatalogParams.FilterCatalogs,
                    "ZINC",
                    None,
                ),
            ),
        ]

        for name, catalog_enum in catalog_names:

            if catalog_enum is None:
                continue

            try:

                params = (
                    FilterCatalog.FilterCatalogParams()
                )

                params.AddCatalog(
                    catalog_enum
                )

                catalog = (
                    FilterCatalog.FilterCatalog(
                        params
                    )
                )

                matches = list(
                    catalog.GetMatches(
                        drug_mol
                    )
                )

                available_catalogs.append(
                    {
                        "name": name,
                        "catalog": catalog,
                        "matches": matches,
                    }
                )

            except Exception:

                pass

        if not available_catalogs:

            st.info(
                "No additional structural-alert "
                "catalogs are available in this RDKit build."
            )

        else:

            for item in available_catalogs:

                name = item["name"]
                matches = item["matches"]

                structural_alert_results.append(
                    {
                        "Catalog": name,
                        "Alerts": len(matches),
                        "Status":
                            "ALERT"
                            if matches
                            else "PASS",
                    }
                )

                if matches:

                    with st.expander(
                        f"{name}: "
                        f"{len(matches)} alert(s)"
                    ):

                        alert_rows = []

                        for match in matches:

                            try:

                                description = (
                                    match.GetDescription()
                                )

                            except Exception:

                                description = (
                                    "Structural alert"
                                )

                            alert_rows.append(
                                {
                                    "Alert":
                                        description
                                }
                            )

                        st.dataframe(
                            pd.DataFrame(
                                alert_rows
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

                else:

                    st.success(
                        f"{name}: no alerts detected."
                    )

            structural_alert_df = (
                pd.DataFrame(
                    structural_alert_results
                )
            )

            st.dataframe(
                structural_alert_df,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as err:

        st.warning(
            f"Structural alert analysis failed: {err}"
        )

    # =================================================
    # MEDICINAL CHEMISTRY SUMMARY
    # =================================================

    st.divider()

    st.subheader(
        "🧠 Medicinal Chemistry Summary"
    )

    summary_rows = [

        {
            "Property":
                "Molecular Weight",
            "Value":
                mw,
            "Interpretation":
                "Typical oral-drug range is often below ~500 Da.",
        },

        {
            "Property":
                "LogP",
            "Value":
                logp,
            "Interpretation":
                "Higher values generally indicate greater lipophilicity.",
        },

        {
            "Property":
                "TPSA",
            "Value":
                tpsa,
            "Interpretation":
                "Higher TPSA generally indicates greater polarity.",
        },

        {
            "Property":
                "HBD",
            "Value":
                hbd,
            "Interpretation":
                "Hydrogen-bond donor count.",
        },

        {
            "Property":
                "HBA",
            "Value":
                hba,
            "Interpretation":
                "Hydrogen-bond acceptor count.",
        },

        {
            "Property":
                "Rotatable Bonds",
            "Value":
                rotatable,
            "Interpretation":
                "Approximate molecular flexibility.",
        },

        {
            "Property":
                "Fraction Csp3",
            "Value":
                fraction_csp3,
            "Interpretation":
                "Higher values generally indicate greater 3D character.",
        },

        {
            "Property":
                "Ring Count",
            "Value":
                rings,
            "Interpretation":
                "Total ring count.",
        },

        {
            "Property":
                "Formal Charge",
            "Value":
                formal_charge,
            "Interpretation":
                "Net formal molecular charge.",
        },

    ]

    summary_df = pd.DataFrame(
        summary_rows
    )

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # OVERALL FILTER SUMMARY
    # =================================================

    st.divider()

    st.subheader(
        "📈 Overall Drug-Likeness Summary"
    )

    rule_groups = {
        "Lipinski":
            lipinski_results,
        "Veber":
            veber_results,
        "Ghose":
            ghose_results,
        "Egan":
            egan_results,
        "Muegge":
            muegge_results,
        "Rule of Three":
            rule_three_results,
    }

    overall_rows = []

    for rule_name, results in (
        rule_groups.items()
    ):

        passed = sum(
            r["Status"] == "PASS"
            for r in results
        )

        total = len(results)

        overall_rows.append(
            {
                "Rule Set":
                    rule_name,

                "Passed":
                    passed,

                "Total":
                    total,

                "Score":
                    passed / total
                    if total
                    else 0,

                "Status":
                    "PASS"
                    if passed == total
                    else "FAIL",
            }
        )

    overall_df = pd.DataFrame(
        overall_rows
    )

    st.dataframe(
        overall_df,
        use_container_width=True,
        hide_index=True,
    )

    # =================================================
    # FINAL INTERPRETATION
    # =================================================

    total_passed = sum(
        row["Passed"]
        for row in overall_rows
    )

    total_criteria = sum(
        row["Total"]
        for row in overall_rows
    )

    overall_score = (
        total_passed / total_criteria
        if total_criteria
        else 0
    )

    final_col1, final_col2, final_col3 = (
        st.columns(3)
    )

    final_col1.metric(
        "Filter Criteria Passed",
        f"{total_passed}/{total_criteria}",
    )

    final_col2.metric(
        "Overall Filter Score",
        f"{overall_score * 100:.1f}%",
    )

    final_col3.metric(
        "QED",
        f"{qed_score:.3f}"
        if np.isfinite(qed_score)
        else "N/A",
    )

    if overall_score >= 0.85:

        st.success(
            "The molecule satisfies a large majority "
            "of the evaluated drug-likeness criteria."
        )

    elif overall_score >= 0.65:

        st.warning(
            "The molecule has a mixed drug-likeness "
            "profile and should be evaluated further."
        )

    else:

        st.error(
            "The molecule violates several commonly "
            "used medicinal-chemistry filters."
        )

    # =================================================
    # EXPORT
    # =================================================

    st.divider()

    st.subheader(
        "💾 Drug Discovery Export"
    )

    export_data = {

        "SMILES":
            Chem.MolToSmiles(
                drug_mol
            ),

        "Formula":
            rdMolDescriptors.CalcMolFormula(
                drug_mol
            ),

        "MolecularWeight":
            mw,

        "LogP":
            logp,

        "TPSA":
            tpsa,

        "HBD":
            hbd,

        "HBA":
            hba,

        "RotatableBonds":
            rotatable,

        "RingCount":
            rings,

        "HeavyAtoms":
            heavy_atoms,

        "FractionCSP3":
            fraction_csp3,

        "FormalCharge":
            formal_charge,

        "QED":
            qed_score,

        "ESOL_LogS":
            esol_log_s,

        "PAINS":
            pains_status,

        "OverallFilterScore":
            overall_score,

    }

    # Add individual rule results

    for rule_name, results in (
        rule_groups.items()
    ):

        passed = sum(
            r["Status"] == "PASS"
            for r in results
        )

        total = len(results)

        export_data[
            f"{rule_name}_Passed"
        ] = passed

        export_data[
            f"{rule_name}_Total"
        ] = total

    export_df = pd.DataFrame(
        [
            export_data
        ]
    )

    st.dataframe(
        export_df,
        use_container_width=True,
        hide_index=True,
    )

    export_csv = export_df.to_csv(
        index=False
    )

    export_json = json.dumps(
        export_data,
        indent=2,
        default=str,
    )

    export_col1, export_col2 = (
        st.columns(2)
    )

    with export_col1:

        st.download_button(
            "⬇️ Download Drug Discovery CSV",
            data=export_csv,
            file_name="drug_discovery_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with export_col2:

        st.download_button(
            "⬇️ Download Drug Discovery JSON",
            data=export_json,
            file_name="drug_discovery_report.json",
            mime="application/json",
            use_container_width=True,
        )





# =====================================================
# QUANTUM CHEMISTRY — PySCF
# =====================================================

if MODULE == "Quantum Chemistry":

    st.header("⚛️ Quantum Chemistry — PySCF")

    # -------------------------------------------------
    # Availability check
    # -------------------------------------------------

    if not PYSCF_AVAILABLE:

        st.error(
            "PySCF is not available in this environment."
        )

        st.code(
            "python -m pip install pyscf"
        )

        st.info(
            "The Quantum Chemistry workspace requires "
            "a working PySCF installation."
        )

        st.stop()

    # -------------------------------------------------
    # Molecule check
    # -------------------------------------------------

    base_mol = st.session_state.get("mol")

    if base_mol is None:

        st.warning(
            "Load or draw a molecule first."
        )

        st.stop()

    # -------------------------------------------------
    # Session state
    # -------------------------------------------------

    if "quantum_results" not in st.session_state:

        st.session_state.quantum_results = None

    if "quantum_output" not in st.session_state:

        st.session_state.quantum_output = ""

    if "quantum_mol" not in st.session_state:

        st.session_state.quantum_mol = None

    # =================================================
    # GEOMETRY SOURCE
    # =================================================

    st.subheader(
        "📐 Molecular Geometry"
    )

    conformer_mol = st.session_state.get(
        "conformer_mol"
    )

    geometry_options = [
        "Generate/use RDKit 3D conformer"
    ]

    if conformer_mol is not None:
        geometry_options.append(
            "Use existing 3D conformer"
        )

    geometry_source = st.radio(
        "Geometry source",
        geometry_options,
    )

    # -------------------------------------------------
    # Prepare quantum molecule
    # -------------------------------------------------

    try:

        if (
            geometry_source
            == "Use existing 3D conformer"
            and conformer_mol is not None
        ):

            quantum_mol = Chem.Mol(
                conformer_mol
            )

            # Use lowest-energy conformer if available
            energies = (
                st.session_state.get(
                    "conformer_energies",
                    []
                )
            )

            valid_energy_indices = [
                i
                for i, e in enumerate(energies)
                if np.isfinite(e)
            ]

            if valid_energy_indices:

                selected_conf = min(
                    valid_energy_indices,
                    key=lambda i:
                        energies[i]
                )

            else:

                selected_conf = 0

        else:

            quantum_mol = Chem.Mol(
                base_mol
            )

            quantum_mol = Chem.AddHs(
                quantum_mol
            )

            quantum_mol.RemoveAllConformers()

            embed_params = AllChem.ETKDGv3()

            embed_params.randomSeed = 42

            conformer_ids = (
                AllChem.EmbedMultipleConfs(
                    quantum_mol,
                    numConfs=1,
                    params=embed_params,
                )
            )

            if not conformer_ids:

                st.error(
                    "Could not generate a 3D geometry "
                    "for the quantum calculation."
                )

                st.stop()

            selected_conf = 0

        # Ensure explicit hydrogens
        if not any(
            atom.GetSymbol() == "H"
            for atom in quantum_mol.GetAtoms()
        ):

            quantum_mol = Chem.AddHs(
                quantum_mol
            )

        # If adding H removed the conformer, regenerate
        if quantum_mol.GetNumConformers() == 0:

            embed_params = AllChem.ETKDGv3()

            embed_params.randomSeed = 42

            result = AllChem.EmbedMolecule(
                quantum_mol,
                params=embed_params,
            )

            if result != 0:

                st.error(
                    "Unable to generate 3D coordinates."
                )

                st.stop()

            selected_conf = 0

        else:

            selected_conf = min(
                selected_conf,
                quantum_mol.GetNumConformers() - 1,
            )

        st.session_state.quantum_mol = (
            quantum_mol
        )

    except Exception as err:

        show_exception(err)

        st.stop()

    # -------------------------------------------------
    # Geometry preview
    # -------------------------------------------------

    with st.expander(
        "🔎 Inspect Quantum Geometry",
        expanded=False,
    ):

        conf = quantum_mol.GetConformer(
            int(selected_conf)
        )

        geometry_rows = []

        for atom in quantum_mol.GetAtoms():

            idx = atom.GetIdx()

            pos = conf.GetAtomPosition(
                idx
            )

            geometry_rows.append(
                {
                    "Index":
                        idx,

                    "Element":
                        atom.GetSymbol(),

                    "X (Å)":
                        pos.x,

                    "Y (Å)":
                        pos.y,

                    "Z (Å)":
                        pos.z,
                }
            )

        geometry_df = pd.DataFrame(
            geometry_rows
        )

        st.dataframe(
            geometry_df,
            use_container_width=True,
            hide_index=True,
        )

    # =================================================
    # CALCULATION SETTINGS
    # =================================================

    st.divider()

    st.subheader(
        "⚙️ Electronic Structure Settings"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        method_family = st.selectbox(
            "Method",
            [
                "RHF",
                "UHF",
                "RKS-DFT",
                "UKS-DFT",
            ],
            index=2,
        )

        if method_family in [
            "RKS-DFT",
            "UKS-DFT",
        ]:

            functional = st.selectbox(
                "DFT Functional",
                [
                    "B3LYP",
                    "PBE",
                    "PBE0",
                    "M06",
                    "M06-2X",
                    "BP86",
                    "TPSS",
                    "CAM-B3LYP",
                ],
                index=0,
            )

        else:

            functional = "N/A"

    with col2:

        basis_set = st.selectbox(
            "Basis Set",
            [
                "sto-3g",
                "3-21g",
                "6-31g",
                "6-31g*",
                "6-31g**",
                "6-31+g*",
                "6-31++g**",
                "def2-svp",
                "def2-tzvp",
                "cc-pvdz",
                "cc-pvtz",
            ],
            index=5,
        )

        charge = st.number_input(
            "Molecular Charge",
            min_value=-20,
            max_value=20,
            value=0,
            step=1,
        )

    with col3:

        multiplicity = st.number_input(
            "Spin Multiplicity",
            min_value=1,
            max_value=21,
            value=1,
            step=1,
        )

        spin = int(
            multiplicity - 1
        )

    st.caption(
        "PySCF uses 2S+1 as the spin multiplicity. "
        "For a closed-shell singlet use multiplicity = 1."
    )

    # =================================================
    # SCF SETTINGS
    # =================================================

    with st.expander(
        "🧮 Advanced SCF Parameters",
        expanded=True,
    ):

        scf_col1, scf_col2, scf_col3 = (
            st.columns(3)
        )

        with scf_col1:

            max_cycle = st.number_input(
                "Maximum SCF cycles",
                min_value=1,
                max_value=1000,
                value=100,
                step=10,
            )

            conv_tol = st.number_input(
                "Energy convergence",
                min_value=1e-14,
                max_value=1e-2,
                value=1e-9,
                format="%.1e",
            )

        with scf_col2:

            conv_tol_grad = st.number_input(
                "Gradient convergence",
                min_value=1e-10,
                max_value=1e-2,
                value=1e-5,
                format="%.1e",
            )

            diis_space = st.number_input(
                "DIIS space",
                min_value=1,
                max_value=50,
                value=8,
                step=1,
            )

        with scf_col3:

            grid_level = st.slider(
                "DFT integration grid level",
                min_value=0,
                max_value=9,
                value=3,
                step=1,
            )

            initial_guess = st.selectbox(
                "Initial guess",
                [
                    "minao",
                    "1e",
                    "atom",
                    "huckel",
                    "vsap",
                ],
                index=0,
            )

    # =================================================
    # ADVANCED OPTIONS
    # =================================================

    with st.expander(
        "🔧 Advanced PySCF Controls"
    ):

        adv_col1, adv_col2 = st.columns(2)

        with adv_col1:

            verbose_level = st.slider(
                "PySCF verbosity",
                min_value=0,
                max_value=9,
                value=4,
            )

            direct_scf = st.checkbox(
                "Use direct SCF",
                value=True,
            )

        with adv_col2:

            level_shift = st.number_input(
                "Level shift",
                min_value=0.0,
                max_value=2.0,
                value=0.0,
                step=0.05,
            )

            damping = st.number_input(
                "SCF damping",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
            )

    # =================================================
    # BUILD PySCF GEOMETRY
    # =================================================

    def build_pyscf_atom_string(
        mol,
        conf_id=0,
    ):

        conf = mol.GetConformer(
            int(conf_id)
        )

        lines = []

        for atom in mol.GetAtoms():

            idx = atom.GetIdx()

            pos = conf.GetAtomPosition(
                idx
            )

            lines.append(
                (
                    f"{atom.GetSymbol()} "
                    f"{pos.x:.12f} "
                    f"{pos.y:.12f} "
                    f"{pos.z:.12f}"
                )
            )

        return "; ".join(
            lines
        )

    # =================================================
    # CALCULATION
    # =================================================

    st.divider()

    st.subheader(
        "🚀 Run Quantum Calculation"
    )
    if st.button(
        "⚛️ Run PySCF Calculation",
        type="primary",
        use_container_width=True,
    ):

        progress = st.progress(0)
        status = st.empty()

        # -----------------------------------------
        # Create temporary PySCF output file
        # -----------------------------------------

        pyscf_output_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".log",
            delete=False,
            encoding="utf-8",
        )

        pyscf_output_path = pyscf_output_file.name

        pyscf_output_file.close()

        try:

            status.info(
                "Preparing PySCF molecule..."
            )

            progress.progress(5)

            atom_string = (
                build_pyscf_atom_string(
                    quantum_mol,
                    selected_conf,
                )
            )

            # -----------------------------------------
            # PySCF molecule
            # -----------------------------------------

            mol_pyscf = gto.M(
                atom=atom_string,
                basis=basis_set,
                charge=int(charge),
                spin=int(spin),
                unit="Angstrom",
                verbose=int(verbose_level),
                output=pyscf_output_path,
            )

            progress.progress(15)
            # -----------------------------------------
            # Select SCF method
            # -----------------------------------------

            if method_family == "RHF":

                mf = scf.RHF(
                    mol_pyscf
                )

            elif method_family == "UHF":

                mf = scf.UHF(
                    mol_pyscf
                )

            elif method_family == "RKS-DFT":

                mf = dft.RKS(
                    mol_pyscf
                )

                mf.xc = functional

            elif method_family == "UKS-DFT":

                mf = dft.UKS(
                    mol_pyscf
                )

                mf.xc = functional

            else:

                raise ValueError(
                    "Unknown quantum method."
                )

            # -----------------------------------------
            # SCF parameters
            # -----------------------------------------

            mf.max_cycle = int(
                max_cycle
            )

            mf.conv_tol = float(
                conv_tol
            )

            mf.conv_tol_grad = float(
                conv_tol_grad
            )

            mf.diis_space = int(
                diis_space
            )

            mf.init_guess = initial_guess

            mf.direct_scf = bool(
                direct_scf
            )

            if level_shift > 0:

                mf.level_shift = float(
                    level_shift
                )

            if damping > 0:

                mf.damp = float(
                    damping
                )

            # -----------------------------------------
            # DFT grid
            # -----------------------------------------

            if method_family in [
                "RKS-DFT",
                "UKS-DFT",
            ]:

                mf.grids.level = int(
                    grid_level
                )

            progress.progress(25)

            status.info(
                "Running SCF..."
            )

            # -----------------------------------------
            # Run calculation
            # -----------------------------------------

            energy = mf.kernel()

            progress.progress(75)

            if not mf.converged:

                status.warning(
                    "SCF did not converge."
                )

            else:

                status.success(
                    "SCF calculation converged."
                )

            # =================================================
            # ORBITAL INFORMATION
            # =================================================

            mo_energy = np.asarray(
                mf.mo_energy
            )

            mo_occ = np.asarray(
                mf.mo_occ
            )

            # -----------------------------------------
            # Restricted vs unrestricted handling
            # -----------------------------------------

            if mo_energy.ndim == 1:

                orbital_energy = mo_energy

                orbital_occupation = mo_occ

                occupied_indices = np.where(
                    mo_occ > 1e-8
                )[0]

                virtual_indices = np.where(
                    mo_occ <= 1e-8
                )[0]

                if len(
                    occupied_indices
                ):

                    homo_index = (
                        occupied_indices[-1]
                    )

                    homo_energy = float(
                        mo_energy[
                            homo_index
                        ]
                    )

                else:

                    homo_index = None

                    homo_energy = np.nan

                if len(
                    virtual_indices
                ):

                    lumo_index = (
                        virtual_indices[0]
                    )

                    lumo_energy = float(
                        mo_energy[
                            lumo_index
                        ]
                    )

                else:

                    lumo_index = None

                    lumo_energy = np.nan

                homo_lumo_gap = (
                    lumo_energy
                    - homo_energy
                    if (
                        np.isfinite(
                            homo_energy
                        )
                        and np.isfinite(
                            lumo_energy
                        )
                    )
                    else np.nan
                )

                orbital_rows = []

                for i in range(
                    len(mo_energy)
                ):

                    orbital_rows.append(
                        {
                            "Orbital":
                                i + 1,

                            "Energy (Hartree)":
                                float(
                                    mo_energy[i]
                                ),

                            "Energy (eV)":
                                float(
                                    mo_energy[i]
                                    * 27.211386245988
                                ),

                            "Occupation":
                                float(
                                    mo_occ[i]
                                ),

                            "Type":
                                (
                                    "Occupied"
                                    if mo_occ[i] > 1e-8
                                    else "Virtual"
                                ),
                        }
                    )

            else:

                # UHF / UKS
                alpha_energy = np.asarray(
                    mo_energy[0]
                )

                beta_energy = np.asarray(
                    mo_energy[1]
                )

                alpha_occ = np.asarray(
                    mo_occ[0]
                )

                beta_occ = np.asarray(
                    mo_occ[1]
                )

                alpha_occ_idx = np.where(
                    alpha_occ > 1e-8
                )[0]

                beta_occ_idx = np.where(
                    beta_occ > 1e-8
                )[0]

                alpha_virt_idx = np.where(
                    alpha_occ <= 1e-8
                )[0]

                beta_virt_idx = np.where(
                    beta_occ <= 1e-8
                )[0]

                alpha_homo = (
                    float(
                        alpha_energy[
                            alpha_occ_idx[-1]
                        ]
                    )
                    if len(
                        alpha_occ_idx
                    )
                    else np.nan
                )

                beta_homo = (
                    float(
                        beta_energy[
                            beta_occ_idx[-1]
                        ]
                    )
                    if len(
                        beta_occ_idx
                    )
                    else np.nan
                )

                alpha_lumo = (
                    float(
                        alpha_energy[
                            alpha_virt_idx[0]
                        ]
                    )
                    if len(
                        alpha_virt_idx
                    )
                    else np.nan
                )

                beta_lumo = (
                    float(
                        beta_energy[
                            beta_virt_idx[0]
                        ]
                    )
                    if len(
                        beta_virt_idx
                    )
                    else np.nan
                )

                alpha_gap = (
                    alpha_lumo
                    - alpha_homo
                    if (
                        np.isfinite(
                            alpha_homo
                        )
                        and np.isfinite(
                            alpha_lumo
                        )
                    )
                    else np.nan
                )

                beta_gap = (
                    beta_lumo
                    - beta_homo
                    if (
                        np.isfinite(
                            beta_homo
                        )
                        and np.isfinite(
                            beta_lumo
                        )
                    )
                    else np.nan
                )

                homo_energy = max(
                    alpha_homo,
                    beta_homo,
                )

                lumo_energy = min(
                    alpha_lumo,
                    beta_lumo,
                )

                homo_lumo_gap = (
                    lumo_energy
                    - homo_energy
                )

                orbital_rows = []

                for i in range(
                    max(
                        len(
                            alpha_energy
                        ),
                        len(
                            beta_energy
                        ),
                    )
                ):

                    row = {
                        "Orbital":
                            i + 1,
                    }

                    if i < len(
                        alpha_energy
                    ):

                        row[
                            "Alpha Energy (eV)"
                        ] = (
                            float(
                                alpha_energy[i]
                                * 27.211386245988
                            )
                        )

                        row[
                            "Alpha Occupation"
                        ] = float(
                            alpha_occ[i]
                        )

                    if i < len(
                        beta_energy
                    ):

                        row[
                            "Beta Energy (eV)"
                        ] = (
                            float(
                                beta_energy[i]
                                * 27.211386245988
                            )
                        )

                        row[
                            "Beta Occupation"
                        ] = float(
                            beta_occ[i]
                        )

                    orbital_rows.append(
                        row
                    )

            # =================================================
            # DIPOLE
            # =================================================

            dipole_debye = None

            try:

                dipole_au = (
                    mf.dip_moment(
                        unit="AU"
                    )
                )

                dipole_debye = np.asarray(
                    dipole_au
                ) * 2.541746

            except Exception:

                dipole_debye = None

            # =================================================
            # MULLIKEN POPULATION
            # =================================================

            mulliken_charges = None

            try:

                mulliken_result = (
                    mf.mulliken_pop(
                        verbose=0
                    )
                )

                if isinstance(
                    mulliken_result,
                    tuple,
                ):

                    mulliken_pop = (
                        mulliken_result[0]
                    )

                    mulliken_charges = (
                        np.asarray(
                            mulliken_pop
                        )
                    )

            except Exception:

                try:

                    dm = mf.make_rdm1()

                    if (
                        np.asarray(dm).ndim
                        == 3
                    ):

                        dm = np.sum(
                            dm,
                            axis=0,
                        )

                    pop, charges = (
                        scf.hf.mulliken_pop(
                            mol_pyscf,
                            dm,
                            verbose=0,
                        )
                    )

                    mulliken_charges = (
                        np.asarray(
                            charges
                        )
                    )

                except Exception:

                    mulliken_charges = None

            progress.progress(90)

            # =================================================
            # ATOMIC RESULTS
            # =================================================

            atomic_rows = []

            for atom_index, atom in enumerate(
                quantum_mol.GetAtoms()
            ):

                element = atom.GetSymbol()

                row = {
                    "Index":
                        atom_index,

                    "Element":
                        element,
                }

                if (
                    mulliken_charges
                    is not None
                    and atom_index
                    < len(
                        mulliken_charges
                    )
                ):

                    row[
                        "Mulliken Charge"
                    ] = float(
                        mulliken_charges[
                            atom_index
                        ]
                    )

                else:

                    row[
                        "Mulliken Charge"
                    ] = np.nan

                atomic_rows.append(
                    row
                )

            # =================================================
            # RESULTS OBJECT
            # =================================================

            results = {

                "method":
                    method_family,

                "functional":
                    functional,

                "basis":
                    basis_set,

                "charge":
                    int(charge),

                "spin":
                    int(spin),

                "multiplicity":
                    int(multiplicity),

                "converged":
                    bool(
                        mf.converged
                    ),

                "scf_energy_hartree":
                    float(energy),

                "scf_energy_ev":
                    float(
                        energy
                        * 27.211386245988
                    ),

                "homo_hartree":
                    float(
                        homo_energy
                    )
                    if np.isfinite(
                        homo_energy
                    )
                    else None,

                "lumo_hartree":
                    float(
                        lumo_energy
                    )
                    if np.isfinite(
                        lumo_energy
                    )
                    else None,

                "homo_lumo_gap_hartree":
                    float(
                        homo_lumo_gap
                    )
                    if np.isfinite(
                        homo_lumo_gap
                    )
                    else None,

                "homo_lumo_gap_ev":
                    float(
                        homo_lumo_gap
                        * 27.211386245988
                    )
                    if np.isfinite(
                        homo_lumo_gap
                    )
                    else None,

                "dipole_debye":
                    (
                        [
                            float(x)
                            for x
                            in dipole_debye
                        ]
                        if dipole_debye
                        is not None
                        else None
                    ),

                "orbitals":
                    orbital_rows,

                "atomic_results":
                    atomic_rows,

                "geometry":
                    geometry_rows,

                "timestamp":
                    datetime.now().isoformat(),

            }

            st.session_state.quantum_results = (
                results
            )

            # -----------------------------------------
            # Read PySCF output
            # -----------------------------------------

            try:

                with open(
                    pyscf_output_path,
                    "r",
                    encoding="utf-8",
                    errors="replace",
                ) as f:

                    st.session_state.quantum_output = f.read()

            except Exception:

                st.session_state.quantum_output = (
                    "PySCF output could not be read."
                )

            finally:

                try:
                    os.remove(
                        pyscf_output_path
                    )
                except Exception:
                    pass
            progress.progress(100)

            status.success(
                "Quantum chemistry calculation finished."
            )

        except Exception as err:

            progress.empty()

            status.error(
                "PySCF calculation failed."
            )

            show_exception(
                err
            )

    # =================================================
    # RESULTS
    # =================================================

    results = (
        st.session_state.get(
            "quantum_results"
        )
    )

    if results is not None:

        st.divider()

        st.header(
            "📊 Quantum Chemistry Results"
        )

        # =================================================
        # CALCULATION SUMMARY
        # =================================================

        st.subheader(
            "Calculation Summary"
        )

        summary_col1, summary_col2, summary_col3, summary_col4 = (
            st.columns(4)
        )

        summary_col1.metric(
            "Method",
            (
                results["functional"]
                if results["functional"]
                != "N/A"
                else results["method"]
            ),
        )

        summary_col2.metric(
            "Basis",
            results["basis"],
        )

        summary_col3.metric(
            "Charge",
            results["charge"],
        )

        summary_col4.metric(
            "Multiplicity",
            results["multiplicity"],
        )

        if results["converged"]:

            st.success(
                "SCF converged successfully."
            )

        else:

            st.warning(
                "SCF did not reach the requested "
                "convergence criteria."
            )

        # =================================================
        # ENERGY
        # =================================================

        st.subheader(
            "⚡ Electronic Energy"
        )

        energy_col1, energy_col2 = (
            st.columns(2)
        )

        energy_col1.metric(
            "SCF Energy",
            f"{results['scf_energy_hartree']:.10f} Eh",
        )

        energy_col2.metric(
            "SCF Energy",
            f"{results['scf_energy_ev']:.6f} eV",
        )

        # =================================================
        # HOMO / LUMO
        # =================================================

        st.subheader(
            "🔬 Frontier Molecular Orbitals"
        )

        homo = results[
            "homo_hartree"
        ]

        lumo = results[
            "lumo_hartree"
        ]

        gap_h = results[
            "homo_lumo_gap_hartree"
        ]

        gap_ev = results[
            "homo_lumo_gap_ev"
        ]

        frontier_col1, frontier_col2, frontier_col3 = (
            st.columns(3)
        )

        frontier_col1.metric(
            "HOMO",
            (
                f"{homo:.6f} Eh"
                if homo is not None
                else "N/A"
            ),
        )

        frontier_col2.metric(
            "LUMO",
            (
                f"{lumo:.6f} Eh"
                if lumo is not None
                else "N/A"
            ),
        )

        frontier_col3.metric(
            "HOMO–LUMO Gap",
            (
                f"{gap_ev:.4f} eV"
                if gap_ev is not None
                else "N/A"
            ),
        )

        # =================================================
        # DIPOLE
        # =================================================

        st.subheader(
            "🧲 Dipole Moment"
        )

        dipole = results[
            "dipole_debye"
        ]

        if dipole is not None:

            dx, dy, dz = dipole

            magnitude = float(
                np.linalg.norm(
                    dipole
                )
            )

            d1, d2, d3, d4 = (
                st.columns(4)
            )

            d1.metric(
                "X",
                f"{dx:.5f} D",
            )

            d2.metric(
                "Y",
                f"{dy:.5f} D",
            )

            d3.metric(
                "Z",
                f"{dz:.5f} D",
            )

            d4.metric(
                "Magnitude",
                f"{magnitude:.5f} D",
            )

        else:

            st.info(
                "Dipole moment could not be calculated."
            )

        # =================================================
        # ORBITAL TABLE
        # =================================================

        st.subheader(
            "🌀 Molecular Orbital Energies"
        )

        orbital_df = pd.DataFrame(
            results["orbitals"]
        )

        st.dataframe(
            orbital_df,
            use_container_width=True,
            hide_index=True,
        )

        # =================================================
        # ATOMIC CHARGES
        # =================================================

        st.subheader(
            "⚛️ Mulliken Atomic Charges"
        )

        atomic_df = pd.DataFrame(
            results["atomic_results"]
        )

        st.dataframe(
            atomic_df,
            use_container_width=True,
            hide_index=True,
        )

        # =================================================
        # GEOMETRY
        # =================================================

        with st.expander(
            "📐 Quantum Geometry"
        ):

            geometry_result_df = (
                pd.DataFrame(
                    results["geometry"]
                )
            )

            st.dataframe(
                geometry_result_df,
                use_container_width=True,
                hide_index=True,
            )

        # =================================================
        # PySCF OUTPUT
        # =================================================

        with st.expander(
            "📜 Full PySCF Output"
        ):

            st.code(
                st.session_state.get(
                    "quantum_output",
                    "No output available.",
                )
            )

        # =================================================
        # EXPORT
        # =================================================

        st.divider()

        st.subheader(
            "💾 Quantum Chemistry Export"
        )

        quantum_json = json.dumps(
            results,
            indent=2,
            default=str,
        )

        st.download_button(
            "⬇️ Download Quantum Results JSON",
            data=quantum_json,
            file_name="quantum_chemistry_results.json",
            mime="application/json",
            use_container_width=True,
        )

        # -------------------------------------------------
        # Orbital CSV
        # -------------------------------------------------

        orbital_csv = (
            orbital_df.to_csv(
                index=False
            )
        )

        atomic_csv = (
            atomic_df.to_csv(
                index=False
            )
        )

        export_col1, export_col2 = (
            st.columns(2)
        )

        with export_col1:

            st.download_button(
                "⬇️ Download Orbital CSV",
                data=orbital_csv,
                file_name="molecular_orbitals.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with export_col2:

            st.download_button(
                "⬇️ Download Atomic Charges CSV",
                data=atomic_csv,
                file_name="mulliken_charges.csv",
                mime="text/csv",
                use_container_width=True,
            )





# =====================================================
# MOLECULAR INTERACTION ANALYSIS
# =====================================================

if MODULE == "Molecular Interactions":

    st.header(
        "🧬 Molecular Interaction Analysis"
    )

    st.caption(
        "Protein–Ligand Contacts • Hydrogen Bonds • "
        "Hydrophobic Interactions • Binding Pocket Analysis"
    )

    # -------------------------------------------------
    # SESSION STATE
    # -------------------------------------------------

    if (
        "interaction_protein"
        not in st.session_state
    ):

        st.session_state.interaction_protein = None

    if (
        "interaction_ligand"
        not in st.session_state
    ):

        st.session_state.interaction_ligand = None

    if (
        "interaction_results"
        not in st.session_state
    ):

        st.session_state.interaction_results = None

    # =================================================
    # INPUTS
    # =================================================

    st.subheader(
        "📁 Structures"
    )

    protein_file = st.file_uploader(
        "Upload Protein PDB",
        type=["pdb"],
        key="interaction_protein_upload",
        help=(
            "Upload a protein structure in PDB format."
        ),
    )

    ligand_file = st.file_uploader(
        "Upload Ligand",
        type=[
            "pdb",
            "mol",
            "sdf",
        ],
        key="interaction_ligand_upload",
    )

    # -------------------------------------------------
    # Use current molecule
    # -------------------------------------------------

    current_molecule = (
        st.session_state.get(
            "mol"
        )
    )

    use_current_molecule = False

    if current_molecule is not None:

        use_current_molecule = st.checkbox(
            "Use molecule from Molecule Builder",
            value=True,
        )

    # =================================================
    # PROTEIN LOADING
    # =================================================

    def load_protein_pdb(
        uploaded_file
    ):

        if uploaded_file is None:

            return None

        raw_pdb_text = (
            uploaded_file
            .read()
            .decode()
        )

        pdb_text, repair_report = (
            clean_pdb_text(
                raw_pdb_text
            )
        )

        if repair_report:

            st.success(
                f"BioChem Studio detected "
                f"and repaired "
                f"{len(repair_report)} "
                f"PDB record(s)."
            )

            with st.expander(
                "🛠️ PDB Repair Report"
            ):

                for item in repair_report:

                    st.write(
                        f"• {item}"
                    )

        protein = (
            Chem.MolFromPDBBlock(
                pdb_text,
                removeHs=False,
                sanitize=False,
            )
        )

        if protein is None:

            raise ValueError(
                "RDKit could not parse "
                "the protein PDB."
            )

        # Attempt sanitization separately.
        try:

            Chem.SanitizeMol(
                protein
            )

        except Exception:

            # Protein PDBs frequently contain
            # unusual residues/metals. Keep the
            # structure for geometric analysis.
            pass

        return protein

    # =================================================
    # LIGAND LOADING
    # =================================================

    def load_ligand_file(
        uploaded_file
    ):

        if uploaded_file is None:

            return None

        name = (
            uploaded_file.name.lower()
        )

        data = (
            uploaded_file.getvalue()
        )

        # ---------------------------------------------
        # PDB
        # ---------------------------------------------

        if name.endswith(
            ".pdb"
        ):

            ligand = (
                Chem.MolFromPDBBlock(
                    data.decode(
                        "utf-8",
                        errors="replace",
                    ),
                    removeHs=False,
                    sanitize=False,
                )
            )

        # ---------------------------------------------
        # MOL
        # ---------------------------------------------

        elif name.endswith(
            ".mol"
        ):

            ligand = (
                Chem.MolFromMolBlock(
                    data.decode(
                        "utf-8",
                        errors="replace",
                    ),
                    removeHs=False,
                    sanitize=False,
                )
            )

        # ---------------------------------------------
        # SDF
        # ---------------------------------------------

        elif name.endswith(
            ".sdf"
        ):

            supplier = (
                Chem.ForwardSDMolSupplier(
                    io.BytesIO(
                        data
                    ),
                    removeHs=False,
                )
            )

            ligand = next(
                (
                    m
                    for m in supplier
                    if m is not None
                ),
                None,
            )

        else:

            raise ValueError(
                "Unsupported ligand format."
            )

        if ligand is None:

            raise ValueError(
                "Could not parse ligand."
            )

        try:

            Chem.SanitizeMol(
                ligand
            )

        except Exception:

            pass

        return ligand

    # =================================================
    # LOAD STRUCTURES
    # =================================================

    if protein_file:

        try:

            protein = load_protein_pdb(
                protein_file
            )

            st.session_state.interaction_protein = (
                protein
            )

            st.success(
                f"Protein loaded: "
                f"{protein.GetNumAtoms()} atoms"
            )

        except Exception as err:

            show_exception(
                err
            )

    if use_current_molecule:

        st.session_state.interaction_ligand = (
            current_molecule
        )

    elif ligand_file:

        try:

            ligand = load_ligand_file(
                ligand_file
            )

            st.session_state.interaction_ligand = (
                ligand
            )

            st.success(
                f"Ligand loaded: "
                f"{ligand.GetNumAtoms()} atoms"
            )

        except Exception as err:

            show_exception(
                err
            )

    # =================================================
    # PARAMETERS
    # =================================================

    st.divider()

    st.subheader(
        "⚙️ Interaction Parameters"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        contact_cutoff = st.number_input(
            "Contact cutoff (Å)",
            min_value=2.0,
            max_value=8.0,
            value=4.0,
            step=0.1,
        )

    with c2:

        hbond_cutoff = st.number_input(
            "H-bond distance cutoff (Å)",
            min_value=2.0,
            max_value=5.0,
            value=3.5,
            step=0.1,
        )

    with c3:

        hydrophobic_cutoff = st.number_input(
            "Hydrophobic cutoff (Å)",
            min_value=2.0,
            max_value=8.0,
            value=4.0,
            step=0.1,
        )

    # =================================================
    # STRUCTURE INFORMATION
    # =================================================

    protein = (
        st.session_state.get(
            "interaction_protein"
        )
    )

    ligand = (
        st.session_state.get(
            "interaction_ligand"
        )
    )

    if protein is not None:

        st.subheader(
            "🧬 Protein Information"
        )

        protein_atoms = (
            protein.GetNumAtoms()
        )

        protein_bonds = (
            protein.GetNumBonds()
        )

        protein_df = (
            get_protein_atom_dataframe(
                protein
            )
        )

        chains = (
            protein_df[
                "Chain"
            ]
            .replace(
                "",
                "Unknown"
            )
            .nunique()
        )

        residues = (
            protein_df[
                [
                    "Residue",
                    "Residue Number",
                    "Chain",
                ]
            ]
            .drop_duplicates()
            .shape[0]
        )

        c1, c2, c3, c4 = (
            st.columns(4)
        )

        c1.metric(
            "Atoms",
            protein_atoms
        )

        c2.metric(
            "Bonds",
            protein_bonds
        )

        c3.metric(
            "Residues",
            residues
        )

        c4.metric(
            "Chains",
            chains
        )

    if ligand is not None:

        st.subheader(
            "🧪 Ligand Information"
        )

        ligand_atoms = (
            ligand.GetNumAtoms()
        )

        ligand_heavy_atoms = (
            ligand.GetNumHeavyAtoms()
        )

        ligand_bonds = (
            ligand.GetNumBonds()
        )

        ligand_df = (
            get_ligand_atom_dataframe(
                ligand
            )
        )

        ligand_hbd = int(
            ligand_df[
                "HBD"
            ].sum()
        )

        ligand_hba = int(
            ligand_df[
                "HBA"
            ].sum()
        )

        c1, c2, c3, c4, c5 = (
            st.columns(5)
        )

        c1.metric(
            "Atoms",
            ligand_atoms
        )

        c2.metric(
            "Heavy Atoms",
            ligand_heavy_atoms
        )

        c3.metric(
            "Bonds",
            ligand_bonds
        )

        c4.metric(
            "HBD",
            ligand_hbd
        )

        c5.metric(
            "HBA",
            ligand_hba
        )

    # =================================================
    # RUN ANALYSIS
    # =================================================

    st.divider()

    if st.button(
        "🔬 Analyze Molecular Interactions",
        type="primary",
        use_container_width=True,
    ):

        if protein is None:

            st.error(
                "Please upload a protein PDB."
            )

            st.stop()

        if ligand is None:

            st.error(
                "Please provide a ligand."
            )

            st.stop()

        progress = st.progress(0)

        status = st.empty()

        try:

            status.info(
                "Analyzing protein-ligand geometry..."
            )

            progress.progress(10)

            (
                contacts,
                hydrogen_bonds,
                hydrophobic_contacts,
            ) = analyze_ligand_protein_contacts(
                protein,
                ligand,
                contact_cutoff=float(
                    contact_cutoff
                ),
                hbond_cutoff=float(
                    hbond_cutoff
                ),
                hydrophobic_cutoff=float(
                    hydrophobic_cutoff
                ),
            )

            progress.progress(65)

            # -----------------------------------------
            # DataFrames
            # -----------------------------------------

            contacts_df = pd.DataFrame(
                contacts
            )

            hbond_df = pd.DataFrame(
                hydrogen_bonds
            )

            hydrophobic_df = pd.DataFrame(
                hydrophobic_contacts
            )

            # -----------------------------------------
            # Residue summary
            # -----------------------------------------

            residue_df = (
                summarize_residue_contacts(
                    contacts
                )
            )

            # -----------------------------------------
            # Centroid
            # -----------------------------------------

            centroid = (
                calculate_ligand_centroid(
                    ligand
                )
            )

            if centroid is not None:

                centroid_list = [
                    round(
                        float(x),
                        4
                    )
                    for x in centroid
                ]

            else:

                centroid_list = None

            # -----------------------------------------
            # Pocket radius
            # -----------------------------------------

            pocket_radius = (
                calculate_pocket_radius(
                    protein,
                    ligand,
                )
            )

            # -----------------------------------------
            # Summary
            # -----------------------------------------

            results = {

                "contacts":
                    contacts,

                "hydrogen_bonds":
                    hydrogen_bonds,

                "hydrophobic_contacts":
                    hydrophobic_contacts,

                "residue_summary":
                    residue_df.to_dict(
                        orient="records"
                    ),

                "ligand_centroid":
                    centroid_list,

                "pocket_radius_A":
                    (
                        round(
                            pocket_radius,
                            3,
                        )
                        if np.isfinite(
                            pocket_radius
                        )
                        else None
                    ),

                "parameters": {
                    "contact_cutoff_A":
                        float(
                            contact_cutoff
                        ),

                    "hbond_cutoff_A":
                        float(
                            hbond_cutoff
                        ),

                    "hydrophobic_cutoff_A":
                        float(
                            hydrophobic_cutoff
                        ),
                },

                "timestamp":
                    datetime.now().isoformat(),
            }

            st.session_state.interaction_results = (
                results
            )

            progress.progress(100)

            status.success(
                "Interaction analysis completed."
            )

        except Exception as err:

            progress.empty()

            status.error(
                "Interaction analysis failed."
            )

            show_exception(
                err
            )

    # =================================================
    # RESULTS
    # =================================================

    results = (
        st.session_state.get(
            "interaction_results"
        )
    )

    if results is not None:

        st.divider()

        st.header(
            "📊 Interaction Results"
        )

        contacts_df = pd.DataFrame(
            results[
                "contacts"
            ]
        )

        hbond_df = pd.DataFrame(
            results[
                "hydrogen_bonds"
            ]
        )

        hydrophobic_df = pd.DataFrame(
            results[
                "hydrophobic_contacts"
            ]
        )

        residue_df = pd.DataFrame(
            results[
                "residue_summary"
            ]
        )

        # =================================================
        # SUMMARY METRICS
        # =================================================

        total_contacts = len(
            contacts_df
        )

        total_hbonds = len(
            hbond_df
        )

        total_hydrophobic = len(
            hydrophobic_df
        )

        unique_residues = (
            residue_df.shape[0]
        )

        c1, c2, c3, c4 = (
            st.columns(4)
        )

        c1.metric(
            "Total Contacts",
            total_contacts,
        )

        c2.metric(
            "Hydrogen Bonds",
            total_hbonds,
        )

        c3.metric(
            "Hydrophobic Contacts",
            total_hydrophobic,
        )

        c4.metric(
            "Contacting Residues",
            unique_residues,
        )

        # =================================================
        # LIGAND CENTROID
        # =================================================

        st.subheader(
            "📍 Ligand Geometry"
        )

        centroid = (
            results[
                "ligand_centroid"
            ]
        )

        c1, c2, c3, c4 = (
            st.columns(4)
        )

        if centroid:

            c1.metric(
                "Centroid X",
                f"{centroid[0]:.3f} Å",
            )

            c2.metric(
                "Centroid Y",
                f"{centroid[1]:.3f} Å",
            )

            c3.metric(
                "Centroid Z",
                f"{centroid[2]:.3f} Å",
            )

        else:

            c1.metric(
                "Centroid",
                "Unavailable"
            )

        pocket_radius = (
            results[
                "pocket_radius_A"
            ]
        )

        c4.metric(
            "Pocket Radius",
            (
                f"{pocket_radius:.3f} Å"
                if pocket_radius
                is not None
                else "N/A"
            ),
        )

        # =================================================
        # RESIDUE CONTACT MAP
        # =================================================

        st.subheader(
            "🧩 Protein Residue Contacts"
        )

        if not residue_df.empty:

            residue_display = (
                residue_df.copy()
            )

            residue_display[
                "Residue ID"
            ] = residue_display.apply(
                residue_key,
                axis=1,
            )

            residue_display = (
                residue_display[
                    [
                        "Residue ID",
                        "Contacts",
                        "Minimum Distance (Å)",
                    ]
                ]
            )

            st.dataframe(
                residue_display,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No protein residues were found "
                "within the selected contact cutoff."
            )

        # =================================================
        # HYDROGEN BONDS
        # =================================================

        st.subheader(
            "🔗 Hydrogen Bonds"
        )

        if not hbond_df.empty:

            st.dataframe(
                hbond_df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No possible hydrogen bonds were "
                "identified within the selected "
                "geometric cutoff."
            )

        # =================================================
        # HYDROPHOBIC CONTACTS
        # =================================================

        st.subheader(
            "🫧 Hydrophobic Contacts"
        )

        if not hydrophobic_df.empty:

            st.dataframe(
                hydrophobic_df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No hydrophobic contacts were "
                "identified within the selected cutoff."
            )

        # =================================================
        # ALL CONTACTS
        # =================================================

        with st.expander(
            "📋 All Protein–Ligand Contacts"
        ):

            if not contacts_df.empty:

                st.dataframe(
                    contacts_df,
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.info(
                    "No contacts detected."
                )

        # =================================================
        # 3D VISUALIZATION
        # =================================================

        st.divider()

        st.header(
            "🧬 3D Interaction Viewer"
        )

        try:

            viewer = py3Dmol.view(
                width=1100,
                height=700,
            )

            # -----------------------------------------
            # Protein
            # -----------------------------------------

            protein_block = (
                Chem.MolToPDBBlock(
                    protein
                )
            )

            viewer.addModel(
                protein_block,
                "pdb",
            )

            viewer.setStyle(
                {
                    "model": 0,
                    "cartoon": {},
                }
            )

            # -----------------------------------------
            # Ligand
            # -----------------------------------------

            ligand_block = (
                Chem.MolToPDBBlock(
                    ligand
                )
            )

            viewer.addModel(
                ligand_block,
                "pdb",
            )

            viewer.setStyle(
                {
                    "model": 1,
                    "stick": {},
                }
            )

            # -----------------------------------------
            # Highlight ligand
            # -----------------------------------------

            viewer.setStyle(
                {
                    "model": 1,
                },
                {
                    "stick": {
                        "radius": 0.18,
                    }
                },
            )

            # -----------------------------------------
            # Hydrogen bonds
            # -----------------------------------------

            for hb in hbond_df.to_dict(
                orient="records"
            ):

                p_idx = (
                    int(
                        hb[
                            "Protein Atom"
                        ]
                    )
                    - 1
                )

                l_idx = (
                    int(
                        hb[
                            "Ligand Atom"
                        ]
                    )
                    - 1
                )

                p = get_atom_coords(
                    protein,
                    p_idx,
                )

                l = get_atom_coords(
                    ligand,
                    l_idx,
                )

                viewer.addCylinder(
                    {
                        "start": {
                            "x": float(p[0]),
                            "y": float(p[1]),
                            "z": float(p[2]),
                        },

                        "end": {
                            "x": float(l[0]),
                            "y": float(l[1]),
                            "z": float(l[2]),
                        },

                        "radius": 0.035,

                        "dashed": True,

                        "fromCap": False,

                        "toCap": False,
                    }
                )

            # -----------------------------------------
            # Hydrophobic contacts
            # -----------------------------------------

            for contact in hydrophobic_df.to_dict(
                orient="records"
            ):

                p_idx = (
                    int(
                        contact[
                            "Protein Atom"
                        ]
                    )
                    - 1
                )

                l_idx = (
                    int(
                        contact[
                            "Ligand Atom"
                        ]
                    )
                    - 1
                )

                p = get_atom_coords(
                    protein,
                    p_idx,
                )

                l = get_atom_coords(
                    ligand,
                    l_idx,
                )

                viewer.addCylinder(
                    {
                        "start": {
                            "x": float(p[0]),
                            "y": float(p[1]),
                            "z": float(p[2]),
                        },

                        "end": {
                            "x": float(l[0]),
                            "y": float(l[1]),
                            "z": float(l[2]),
                        },

                        "radius": 0.025,

                        "dashed": True,

                        "fromCap": False,

                        "toCap": False,
                    }
                )

            viewer.zoomTo()

            showmol(
                viewer,
                height=700,
            )

        except Exception as err:

            st.warning(
                "3D interaction viewer could not "
                "be rendered."
            )

            with st.expander(
                "3D Viewer Technical Details"
            ):

                st.code(
                    traceback.format_exc()
                )

        # =================================================
        # EXPORT
        # =================================================

        st.divider()

        st.header(
            "💾 Interaction Export"
        )

        # -----------------------------------------
        # JSON
        # -----------------------------------------

        interaction_json = json.dumps(
            results,
            indent=2,
            default=str,
        )

        st.download_button(
            "⬇️ Download Complete JSON",
            data=interaction_json,
            file_name=(
                "molecular_interactions.json"
            ),
            mime="application/json",
            use_container_width=True,
        )

        # -----------------------------------------
        # Contacts CSV
        # -----------------------------------------

        if not contacts_df.empty:

            st.download_button(
                "⬇️ Download Contacts CSV",
                data=contacts_df.to_csv(
                    index=False
                ),
                file_name=(
                    "protein_ligand_contacts.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

        # -----------------------------------------
        # H-bond CSV
        # -----------------------------------------

        if not hbond_df.empty:

            st.download_button(
                "⬇️ Download Hydrogen Bonds CSV",
                data=hbond_df.to_csv(
                    index=False
                ),
                file_name=(
                    "hydrogen_bonds.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

        # -----------------------------------------
        # Hydrophobic CSV
        # -----------------------------------------

        if not hydrophobic_df.empty:

            st.download_button(
                "⬇️ Download Hydrophobic Contacts CSV",
                data=hydrophobic_df.to_csv(
                    index=False
                ),
                file_name=(
                    "hydrophobic_contacts.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )






if MODULE == "Molecular Dynamics":
    # ============================================================
    # 🧪 REACTION & RETROSYNTHESIS LAB
    # ============================================================

    st.header("🧪 Reaction & Retrosynthesis Lab")

    st.caption(
        "Reaction design, SMARTS-based transformation, "
        "bond-disconnection analysis and synthetic-fragment exploration "
        "powered by RDKit."
    )

    # ============================================================
    # MOLECULE DISCOVERY
    # ============================================================

    reaction_mol = None

    # Try common molecule variable names used in BioChem Studio.
    _possible_molecule_names = (
        "quantum_mol",
        "molecule",
        "mol",
        "rdkit_mol",
        "builder_mol",
    )

    for _name in _possible_molecule_names:

        if _name in globals():

            _candidate = globals()[_name]

            try:

                if (
                    _candidate is not None
                    and isinstance(_candidate, Chem.Mol)
                ):
                    reaction_mol = _candidate
                    break

            except Exception:
                pass


    # Session-state fallback
    if reaction_mol is None:

        for _key in _possible_molecule_names:

            if _key in st.session_state:

                _candidate = st.session_state[_key]

                try:

                    if (
                        _candidate is not None
                        and isinstance(_candidate, Chem.Mol)
                    ):
                        reaction_mol = _candidate
                        break

                except Exception:
                    pass


    # ============================================================
    # MOLECULE CHECK
    # ============================================================

    if reaction_mol is None:

        st.info(
            "🧬 Build or import a molecule in Molecular Builder "
            "before using the Reaction & Retrosynthesis Lab."
        )

    else:

        try:

            Chem.SanitizeMol(reaction_mol)

        except Exception as err:

            st.error(
                "The current Molecular Builder molecule "
                "could not be sanitized by RDKit."
            )

            with st.expander(
                "Technical details"
            ):

                st.code(str(err))

        else:

            # ====================================================
            # MOLECULE SUMMARY
            # ====================================================

            st.subheader(
                "🧬 Current Builder Molecule"
            )

            current_smiles = Chem.MolToSmiles(
                reaction_mol,
                canonical=True,
            )

            current_formula = (
                rdMolDescriptors.CalcMolFormula(
                    reaction_mol
                )
            )

            current_mw = Descriptors.MolWt(
                reaction_mol
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Atoms",
                reaction_mol.GetNumAtoms(),
            )

            c2.metric(
                "Bonds",
                reaction_mol.GetNumBonds(),
            )

            c3.metric(
                "Molecular Weight",
                f"{current_mw:.2f} Da",
            )

            st.code(
                current_smiles,
                language="text",
            )

            st.caption(
                f"Formula: {current_formula}"
            )

            # ====================================================
            # TABS
            # ====================================================

            (
                reaction_tab,
                retrosynthesis_tab,
                fragments_tab,
                analysis_tab,
                export_tab,
            ) = st.tabs(
                [
                    "⚗️ Reaction Builder",
                    "✂️ Retrosynthesis",
                    "🧩 Fragments",
                    "🔬 Reaction Analysis",
                    "📥 Export",
                ]
            )

            # ====================================================
            # REACTION BUILDER
            # ====================================================

            with reaction_tab:

                st.subheader(
                    "⚗️ SMARTS Reaction Builder"
                )

                st.write(
                    "Apply an RDKit reaction SMARTS transformation "
                    "to the current Builder molecule."
                )

                # ------------------------------------------------
                # EXAMPLES
                # ------------------------------------------------

                reaction_examples = {

                    "Custom":

                        "",

                    "Ester hydrolysis example":

                        "[C:1](=[O:2])-[O:3]>>"
                        "[C:1](=[O:2])-[OH]",

                    "Amide hydrolysis example":

                        "[C:1](=[O:2])-[N:3]>>"
                        "[C:1](=[O:2])-[OH]",

                    "Alcohol oxidation example":

                        "[C:1]-[OH:2]>>"
                        "[C:1]=[O:2]",

                }

                selected_example = st.selectbox(
                    "Reaction template",
                    list(
                        reaction_examples.keys()
                    ),
                )

                default_smarts = reaction_examples[
                    selected_example
                ]

                reaction_smarts = st.text_area(
                    "Reaction SMARTS",
                    value=default_smarts,
                    height=120,
                    help=(
                        "Format: reactants>>products "
                        "or reactants.reagent>>products."
                    ),
                )

                # ------------------------------------------------
                # OPTIONAL REACTANT SMILES
                # ------------------------------------------------

                use_builder = st.checkbox(
                    "Use Molecular Builder molecule as reactant",
                    value=True,
                )

                if use_builder:

                    reactant_smiles = current_smiles

                    st.info(
                        "Builder molecule selected automatically."
                    )

                else:

                    reactant_smiles = st.text_area(
                        "Reactant SMILES",
                        value=current_smiles,
                        height=100,
                    )

                # ------------------------------------------------
                # RUN REACTION
                # ------------------------------------------------

                if st.button(
                    "⚗️ Run Reaction",
                    type="primary",
                    width="stretch",
                ):

                    if not reaction_smarts.strip():

                        st.warning(
                            "Enter a reaction SMARTS first."
                        )

                    else:

                        try:

                            rxn = rdChemReactions.ReactionFromSmarts(
                                reaction_smarts
                            )

                            if rxn is None:

                                raise ValueError(
                                    "RDKit could not parse "
                                    "the reaction SMARTS."
                                )

                            reactant = Chem.MolFromSmiles(
                                reactant_smiles
                            )

                            if reactant is None:

                                raise ValueError(
                                    "Invalid reactant SMILES."
                                )

                            Chem.SanitizeMol(
                                reactant
                            )

                            # ------------------------------------
                            # REACTION EXECUTION
                            # ------------------------------------

                            products = rxn.RunReactants(
                                (reactant,)
                            )

                            unique_products = {}

                            for product_tuple in products:

                                for product in product_tuple:

                                    try:

                                        Chem.SanitizeMol(
                                            product
                                        )

                                        product_smiles = (
                                            Chem.MolToSmiles(
                                                product,
                                                canonical=True,
                                            )
                                        )

                                        unique_products[
                                            product_smiles
                                        ] = product

                                    except Exception:
                                        continue

                            if not unique_products:

                                st.warning(
                                    "The reaction SMARTS did not "
                                    "produce a valid product."
                                )

                            else:

                                product_list = list(
                                    unique_products.values()
                                )

                                st.session_state[
                                    "reaction_products"
                                ] = product_list

                                st.session_state[
                                    "reaction_smarts"
                                ] = reaction_smarts

                                st.session_state[
                                    "reaction_reactant"
                                ] = reactant

                                st.success(
                                    f"✅ Generated "
                                    f"{len(product_list)} "
                                    f"unique product(s)."
                                )

                        except Exception as err:

                            st.error(
                                "Reaction execution failed."
                            )

                            with st.expander(
                                "Technical details"
                            ):

                                st.code(
                                    str(err)
                                )

                # ------------------------------------------------
                # PRODUCT RESULTS
                # ------------------------------------------------

                if (
                    "reaction_products"
                    in st.session_state
                ):

                    products = st.session_state[
                        "reaction_products"
                    ]

                    st.divider()

                    st.subheader(
                        "🧪 Generated Products"
                    )

                    for i, product in enumerate(
                        products,
                        start=1,
                    ):

                        product_smiles = (
                            Chem.MolToSmiles(
                                product,
                                canonical=True,
                            )
                        )

                        product_formula = (
                            rdMolDescriptors.CalcMolFormula(
                                product
                            )
                        )

                        product_mw = (
                            Descriptors.MolWt(
                                product
                            )
                        )

                        with st.expander(
                            f"Product {i}",
                            expanded=True,
                        ):

                            c1, c2, c3 = st.columns(3)

                            c1.metric(
                                "Atoms",
                                product.GetNumAtoms(),
                            )

                            c2.metric(
                                "MW",
                                f"{product_mw:.2f} Da",
                            )

                            c3.metric(
                                "Δ MW",
                                f"{product_mw - current_mw:+.2f} Da",
                            )

                            st.write(
                                f"**Formula:** {product_formula}"
                            )

                            st.code(
                                product_smiles,
                                language="text",
                            )

                            # ------------------------------------
                            # 2D STRUCTURE
                            # ------------------------------------

                            try:

                                image = Draw.MolToImage(
                                    product,
                                    size=(500, 400),
                                )

                                st.image(
                                    image,
                                    caption=f"Product {i}",
                                )

                            except Exception:
                                pass

            # ====================================================
            # RETROSYNTHESIS
            # ====================================================

            with retrosynthesis_tab:

                st.subheader(
                    "✂️ Retrosynthetic Disconnection Explorer"
                )

                st.write(
                    "Identify selected single bonds and generate "
                    "fragment candidates by disconnecting them. "
                    "This is a rule-based structural explorer, "
                    "not an AI retrosynthesis predictor."
                )

                # ------------------------------------------------
                # BOND TYPES
                # ------------------------------------------------

                allowed_bond_types = st.multiselect(
                    "Bond types to investigate",
                    [
                        "C-C",
                        "C-N",
                        "C-O",
                        "C-S",
                        "C-F",
                        "C-Cl",
                        "C-Br",
                        "C-I",
                    ],
                    default=[
                        "C-C",
                        "C-N",
                        "C-O",
                    ],
                )

                include_aromatic = st.checkbox(
                    "Include aromatic bonds",
                    value=False,
                )

                max_disconnections = st.number_input(
                    "Maximum candidate disconnections",
                    min_value=1,
                    max_value=100,
                    value=25,
                    step=1,
                )

                # ------------------------------------------------
                # HELPER
                # ------------------------------------------------

                def _element_pair(
                    atom_a,
                    atom_b,
                ):

                    e1 = atom_a.GetSymbol()
                    e2 = atom_b.GetSymbol()

                    return "-".join(
                        sorted(
                            [e1, e2]
                        )
                    )

                # ------------------------------------------------
                # FIND CANDIDATE BONDS
                # ------------------------------------------------

                candidate_bonds = []

                for bond in reaction_mol.GetBonds():

                    atom_a = bond.GetBeginAtom()
                    atom_b = bond.GetEndAtom()

                    pair = _element_pair(
                        atom_a,
                        atom_b,
                    )

                    if pair not in allowed_bond_types:
                        continue

                    if (
                        bond.GetIsAromatic()
                        and not include_aromatic
                    ):
                        continue

                    candidate_bonds.append(
                        {
                            "Bond Index":
                                bond.GetIdx(),

                            "Atom 1":
                                atom_a.GetIdx(),

                            "Atom 2":
                                atom_b.GetIdx(),

                            "Element Pair":
                                pair,

                            "Bond Type":
                                str(
                                    bond.GetBondType()
                                ),

                            "Aromatic":
                                bond.GetIsAromatic(),
                        }
                    )

                if not candidate_bonds:

                    st.info(
                        "No bonds matching the selected "
                        "disconnection criteria were found."
                    )

                else:

                    candidate_bonds = (
                        candidate_bonds[
                            :int(max_disconnections)
                        ]
                    )

                    candidate_df = pd.DataFrame(
                        candidate_bonds
                    )

                    st.dataframe(
                        candidate_df,
                        width="stretch",
                        hide_index=True,
                    )

                    selected_bond_index = st.selectbox(
                        "Select bond to disconnect",
                        [
                            item["Bond Index"]
                            for item in candidate_bonds
                        ],
                    )

                    if st.button(
                        "✂️ Generate Disconnection",
                        width="stretch",
                    ):

                        try:

                            editable = Chem.RWMol(
                                reaction_mol
                            )

                            bond = editable.GetBondWithIdx(
                                int(
                                    selected_bond_index
                                )
                            )

                            atom1 = bond.GetBeginAtomIdx()
                            atom2 = bond.GetEndAtomIdx()

                            editable.RemoveBond(
                                atom1,
                                atom2,
                            )

                            disconnected = (
                                editable.GetMol()
                            )

                            Chem.SanitizeMol(
                                disconnected
                            )

                            fragments = (
                                Chem.GetMolFrags(
                                    disconnected,
                                    asMols=True,
                                    sanitizeFrags=True,
                                )
                            )

                            valid_fragments = []

                            for fragment in fragments:

                                try:

                                    Chem.SanitizeMol(
                                        fragment
                                    )

                                    valid_fragments.append(
                                        fragment
                                    )

                                except Exception:
                                    continue

                            st.session_state[
                                "retro_fragments"
                            ] = valid_fragments

                            st.session_state[
                                "retro_bond"
                            ] = selected_bond_index

                            st.success(
                                f"Generated "
                                f"{len(valid_fragments)} "
                                f"fragment(s)."
                            )

                        except Exception as err:

                            st.error(
                                "Disconnection failed."
                            )

                            st.code(
                                str(err)
                            )

                    # ------------------------------------------------
                    # SHOW FRAGMENTS
                    # ------------------------------------------------

                    if (
                        "retro_fragments"
                        in st.session_state
                    ):

                        fragments = st.session_state[
                            "retro_fragments"
                        ]

                        st.divider()

                        st.subheader(
                            "🧩 Retrosynthetic Fragments"
                        )

                        for i, fragment in enumerate(
                            fragments,
                            start=1,
                        ):

                            frag_smiles = (
                                Chem.MolToSmiles(
                                    fragment,
                                    canonical=True,
                                )
                            )

                            frag_formula = (
                                rdMolDescriptors.CalcMolFormula(
                                    fragment
                                )
                            )

                            frag_mw = (
                                Descriptors.MolWt(
                                    fragment
                                )
                            )

                            with st.expander(
                                f"Fragment {i}",
                                expanded=True,
                            ):

                                c1, c2 = st.columns(2)

                                c1.metric(
                                    "Atoms",
                                    fragment.GetNumAtoms(),
                                )

                                c2.metric(
                                    "MW",
                                    f"{frag_mw:.2f} Da",
                                )

                                st.write(
                                    f"**Formula:** "
                                    f"{frag_formula}"
                                )

                                st.code(
                                    frag_smiles,
                                    language="text",
                                )

                                try:

                                    image = Draw.MolToImage(
                                        fragment,
                                        size=(400, 300),
                                    )

                                    st.image(
                                        image
                                    )

                                except Exception:
                                    pass

            # ====================================================
            # FRAGMENT ANALYSIS
            # ====================================================

            with fragments_tab:

                st.subheader(
                    "🧩 Molecular Fragment Explorer"
                )

                st.write(
                    "Inspect the structural fragments contained "
                    "within the current molecule."
                )

                fragment_smarts = st.text_area(
                    "Fragment SMARTS",
                    value="",
                    height=100,
                    placeholder=(
                        "Example: c1ccccc1"
                    ),
                )

                if st.button(
                    "🔎 Find Fragment",
                    width="stretch",
                ):

                    if not fragment_smarts.strip():

                        st.warning(
                            "Enter a SMARTS pattern."
                        )

                    else:

                        try:

                            query = Chem.MolFromSmarts(
                                fragment_smarts
                            )

                            if query is None:

                                raise ValueError(
                                    "Invalid SMARTS."
                                )

                            matches = reaction_mol.GetSubstructMatches(
                                query
                            )

                            if not matches:

                                st.info(
                                    "No matching fragments found."
                                )

                            else:

                                st.success(
                                    f"Found "
                                    f"{len(matches)} "
                                    f"matching fragment(s)."
                                )

                                rows = []

                                for index, match in enumerate(
                                    matches,
                                    start=1,
                                ):

                                    rows.append(
                                        {
                                            "Match":
                                                index,

                                            "Atoms":
                                                ", ".join(
                                                    str(x)
                                                    for x in match
                                                ),
                                        }
                                    )

                                st.dataframe(
                                    pd.DataFrame(rows),
                                    width="stretch",
                                    hide_index=True,
                                )

                                # Highlight first match

                                highlight_atoms = list(
                                    matches[0]
                                )

                                try:

                                    image = Draw.MolToImage(
                                        reaction_mol,
                                        size=(700, 500),
                                        highlightAtoms=highlight_atoms,
                                    )

                                    st.image(
                                        image,
                                        caption="First matching fragment",
                                    )

                                except Exception:
                                    pass

                        except Exception as err:

                            st.error(
                                "Fragment search failed."
                            )

                            st.code(
                                str(err)
                            )

                # ------------------------------------------------
                # COMMON FUNCTIONAL GROUPS
                # ------------------------------------------------

                st.divider()

                st.subheader(
                    "🧪 Functional Group Scanner"
                )

                functional_groups = {

                    "Alcohol":
                        "[OX2H][CX4]",

                    "Phenol":
                        "[OX2H][c]",

                    "Carboxylic acid":
                        "C(=O)[OX2H1]",

                    "Ester":
                        "C(=O)O[#6]",

                    "Amide":
                        "C(=O)N",

                    "Amine":
                        "[NX3;H2,H1,H0;!$(NC=O)]",

                    "Ketone":
                        "[#6][CX3](=O)[#6]",

                    "Aldehyde":
                        "[CX3H1](=O)",

                    "Ether":
                        "[OD2]([#6])[#6]",

                    "Nitrile":
                        "C#N",

                    "Alkene":
                        "C=C",

                    "Alkyne":
                        "C#C",

                    "Aromatic ring":
                        "c1ccccc1",

                }

                fg_rows = []

                for name, smarts in functional_groups.items():

                    query = Chem.MolFromSmarts(
                        smarts
                    )

                    if query is None:
                        continue

                    matches = reaction_mol.GetSubstructMatches(
                        query
                    )

                    fg_rows.append(
                        {
                            "Functional Group":
                                name,

                            "SMARTS":
                                smarts,

                            "Matches":
                                len(matches),

                            "Present":
                                "Yes"
                                if matches
                                else "No",
                        }
                    )

                fg_df = pd.DataFrame(
                    fg_rows
                )

                st.dataframe(
                    fg_df,
                    width="stretch",
                    hide_index=True,
                )

            # ====================================================
            # REACTION ANALYSIS
            # ====================================================

            with analysis_tab:

                st.subheader(
                    "🔬 Reaction & Molecular Analysis"
                )

                if (
                    "reaction_products"
                    not in st.session_state
                ):

                    st.info(
                        "Run a reaction first to analyze "
                        "its products."
                    )

                else:

                    reactant = st.session_state.get(
                        "reaction_reactant",
                        reaction_mol,
                    )

                    products = st.session_state[
                        "reaction_products"
                    ]

                    rows = []

                    reactant_formula = (
                        rdMolDescriptors.CalcMolFormula(
                            reactant
                        )
                    )

                    reactant_mw = (
                        Descriptors.MolWt(
                            reactant
                        )
                    )

                    for i, product in enumerate(
                        products,
                        start=1,
                    ):

                        product_formula = (
                            rdMolDescriptors.CalcMolFormula(
                                product
                            )
                        )

                        product_mw = (
                            Descriptors.MolWt(
                                product
                            )
                        )

                        rows.append(
                            {
                                "Product":
                                    i,

                                "Formula":
                                    product_formula,

                                "MW":
                                    round(
                                        product_mw,
                                        3,
                                    ),

                                "Δ MW":
                                    round(
                                        product_mw
                                        - reactant_mw,
                                        3,
                                    ),

                                "Atoms":
                                    product.GetNumAtoms(),

                                "Bonds":
                                    product.GetNumBonds(),

                                "SMILES":
                                    Chem.MolToSmiles(
                                        product
                                    ),
                            }
                        )

                    result_df = pd.DataFrame(
                        rows
                    )

                    st.dataframe(
                        result_df,
                        width="stretch",
                        hide_index=True,
                    )

                    # ------------------------------------------------
                    # REACTION SUMMARY
                    # ------------------------------------------------

                    st.divider()

                    st.subheader(
                        "📋 Reaction Summary"
                    )

                    st.write(
                        f"**Reactant formula:** "
                        f"{reactant_formula}"
                    )

                    st.write(
                        f"**Reactant MW:** "
                        f"{reactant_mw:.3f} Da"
                    )

                    st.write(
                        f"**Products generated:** "
                        f"{len(products)}"
                    )

                    if (
                        "reaction_smarts"
                        in st.session_state
                    ):

                        st.write(
                            "**Reaction SMARTS:**"
                        )

                        st.code(
                            st.session_state[
                                "reaction_smarts"
                            ],
                            language="text",
                        )

                    # ------------------------------------------------
                    # PRODUCT SELECTOR
                    # ------------------------------------------------

                    selected_product_number = st.selectbox(
                        "Inspect product",
                        list(
                            range(
                                1,
                                len(products) + 1
                            )
                        ),
                    )

                    selected_product = products[
                        selected_product_number - 1
                    ]

                    # ------------------------------------------------
                    # STRUCTURAL COMPARISON
                    # ------------------------------------------------

                    st.divider()

                    st.subheader(
                        "🔍 Reactant → Product Comparison"
                    )

                    try:

                        mcs = rdFMCS.FindMCS(
                            [
                                reactant,
                                selected_product,
                            ],
                            timeout=5,
                            ringMatchesRingOnly=True,
                            completeRingsOnly=True,
                        )

                        if not mcs.canceled:

                            common_smarts = (
                                mcs.smartsString
                            )

                            st.write(
                                f"**Maximum common "
                                f"substructure atoms:** "
                                f"{mcs.numAtoms}"
                            )

                            st.code(
                                common_smarts,
                                language="text",
                            )

                    except Exception as err:

                        st.warning(
                            "MCS comparison could not be calculated."
                        )

                    # ------------------------------------------------
                    # MOLECULAR PROPERTY CHANGE
                    # ------------------------------------------------

                    st.divider()

                    st.subheader(
                        "📊 Property Changes"
                    )

                    property_rows = []

                    properties = {

                        "Molecular Weight":
                            lambda m:
                            Descriptors.MolWt(m),

                        "LogP":
                            lambda m:
                            Descriptors.MolLogP(m),

                        "TPSA":
                            lambda m:
                            rdMolDescriptors.CalcTPSA(m),

                        "H-Bond Donors":
                            lambda m:
                            rdMolDescriptors.CalcNumHBD(m),

                        "H-Bond Acceptors":
                            lambda m:
                            rdMolDescriptors.CalcNumHBA(m),

                        "Rotatable Bonds":
                            lambda m:
                            rdMolDescriptors.CalcNumRotatableBonds(
                                m
                            ),

                        "Rings":
                            lambda m:
                            rdMolDescriptors.CalcNumRings(m),

                    }

                    for name, function in properties.items():

                        before = function(
                            reactant
                        )

                        after = function(
                            selected_product
                        )

                        property_rows.append(
                            {
                                "Property":
                                    name,

                                "Reactant":
                                    round(
                                        float(before),
                                        3,
                                    ),

                                "Product":
                                    round(
                                        float(after),
                                        3,
                                    ),

                                "Change":
                                    round(
                                        float(after - before),
                                        3,
                                    ),
                            }
                        )

                    st.dataframe(
                        pd.DataFrame(
                            property_rows
                        ),
                        width="stretch",
                        hide_index=True,
                    )

            # ====================================================
            # EXPORT
            # ====================================================

            with export_tab:

                st.subheader(
                    "📥 Export Reaction Data"
                )

                export_data = {

                    "reactant_smiles":
                        current_smiles,

                    "reactant_formula":
                        current_formula,

                    "reactant_molecular_weight":
                        current_mw,

                }

                if (
                    "reaction_smarts"
                    in st.session_state
                ):

                    export_data[
                        "reaction_smarts"
                    ] = st.session_state[
                        "reaction_smarts"
                    ]

                if (
                    "reaction_products"
                    in st.session_state
                ):

                    products = st.session_state[
                        "reaction_products"
                    ]

                    export_data[
                        "products"
                    ] = [

                        {
                            "smiles":
                                Chem.MolToSmiles(
                                    product
                                ),

                            "formula":
                                rdMolDescriptors.CalcMolFormula(
                                    product
                                ),

                            "molecular_weight":
                                Descriptors.MolWt(
                                    product
                                ),

                            "atoms":
                                product.GetNumAtoms(),

                            "bonds":
                                product.GetNumBonds(),

                        }

                        for product in products

                    ]

                # ------------------------------------------------
                # JSON
                # ------------------------------------------------

                json_data = json.dumps(
                    export_data,
                    indent=4,
                )

                st.download_button(
                    "📄 Download JSON",
                    data=json_data,
                    file_name="reaction_analysis.json",
                    mime="application/json",
                    width="stretch",
                )

                # ------------------------------------------------
                # CSV
                # ------------------------------------------------

                if (
                    "reaction_products"
                    in st.session_state
                ):

                    csv_rows = []

                    for i, product in enumerate(
                        st.session_state[
                            "reaction_products"
                        ],
                        start=1,
                    ):

                        csv_rows.append(
                            {
                                "Product":
                                    i,

                                "SMILES":
                                    Chem.MolToSmiles(
                                        product
                                    ),

                                "Formula":
                                    rdMolDescriptors.CalcMolFormula(
                                        product
                                    ),

                                "Molecular Weight":
                                    Descriptors.MolWt(
                                        product
                                    ),

                                "Atoms":
                                    product.GetNumAtoms(),

                                "Bonds":
                                    product.GetNumBonds(),

                            }
                        )

                    csv_data = pd.DataFrame(
                        csv_rows
                    ).to_csv(
                        index=False
                    )

                    st.download_button(
                        "📊 Download CSV",
                        data=csv_data,
                        file_name="reaction_products.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                # ------------------------------------------------
                # REACTION SMILES
                # ------------------------------------------------

                if (
                    "reaction_reactant"
                    in st.session_state
                    and "reaction_products"
                    in st.session_state
                ):

                    reactant = st.session_state[
                        "reaction_reactant"
                    ]

                    reactant_smiles = (
                        Chem.MolToSmiles(
                            reactant
                        )
                    )

                    product_smiles = ".".join(
                        Chem.MolToSmiles(
                            product
                        )
                        for product in
                        st.session_state[
                            "reaction_products"
                        ]
                    )

                    reaction_smiles = (
                        reactant_smiles
                        + ">>"
                        + product_smiles
                    )

                    st.subheader(
                        "⚗️ Reaction SMILES"
                    )

                    st.code(
                        reaction_smiles,
                        language="text",
                    )

                    st.download_button(
                        "📋 Download Reaction SMILES",
                        data=reaction_smiles,
                        file_name="reaction.smi",
                        mime="text/plain",
                        width="stretch",
                    )








