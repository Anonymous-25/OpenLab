import streamlit as st
from streamlit_ketcher import st_ketcher
from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    AllChem,
    rdMolDescriptors,
    QED,
    Lipinski,
    FilterCatalog
)
import py3Dmol
from stmol import showmol
import pandas as pd
import numpy as np
import tempfile
import os
import requests
# --- ADVANCED ENGINE IMPORTS WITH DYNAMIC FALLBACKS ---
try:
    from pyscf import gto, dft
    PYSCF_AVAILABLE = True
except ImportError:
    PYSCF_AVAILABLE = False
try:
    from vina import Vina
    import meeko
    VINA_AVAILABLE = True
except ImportError:
    VINA_AVAILABLE = False
try:
    import openmm
    import openmm.app as openmm_app
    import openmm.unit as openmm_unit
    OPENMM_AVAILABLE = True
except ImportError:
    OPENMM_AVAILABLE = False
try:
    import deepchem as dc
    DEEPCHEM_AVAILABLE = True
except ImportError:
    DEEPCHEM_AVAILABLE = False
st.set_page_config(layout="wide", page_title="BioChem Studio Enterprise Ultimate")
st.title("BioChem Studio Enterprise Ultimate Platform")
# --- CACHED RESOURCES ---
@st.cache_resource
def load_pains_catalog():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)
pains_catalog = load_pains_catalog()
# --- COMPUTATIONAL ENGINES & HELPERS ---
def fetch_iupac_name(smiles):
    """Fetch official IUPAC name using PubChem API fallback."""
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{requests.utils.quote(smiles)}/property/IUPACName/JSON"
        res = requests.get(url, timeout=3)
        if res.status_code == 200:
            data = res.json()
            return data["PropertyTable"]["Properties"][0].get("IUPACName", "N/A")
    except Exception:
        pass
    return "Unavailable (Offline Mode)"
def predict_esol_solubility(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    heavy_atoms = mol.GetNumHeavyAtoms()
    aromatic_prop = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0
    return 0.16 - (0.63 * logp) - (0.0062 * mw) - (0.41 * rot_bonds) + (0.85 * aromatic_prop)
def run_pyscf_dft(mol_input):
    if not PYSCF_AVAILABLE:
        raise ImportError("PySCF package is not installed.")
    mol = Chem.AddHs(mol_input)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    atom_coords = []
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        atom_coords.append(f"{atom.GetSymbol()} {pos.x:.4f} {pos.y:.4f} {pos.z:.4f}")
    pyscf_mol = gto.M(
        atom="; ".join(atom_coords),
        basis='6-31g',
        spin=0,
        charge=0,
        unit='Angstrom'
    )
    mf = dft.RKS(pyscf_mol)
    mf.xc = 'b3lyp'
    mf.kernel()
    mo_energies = mf.mo_energy
    mo_occ = mf.mo_occ
    homo_idx = np.max(np.where(mo_occ > 0)[0])
    lumo_idx = homo_idx + 1
    HARTREE_TO_EV = 27.2114
    homo_ev = mo_energies[homo_idx] * HARTREE_TO_EV
    lumo_ev = mo_energies[lumo_idx] * HARTREE_TO_EV
    pop, charges = mf.mulliken_pop()
    mulliken_list = []
    for idx, atom in enumerate(pyscf_mol.format_atom(pyscf_mol._atom)):
        mulliken_list.append({
            "Index": idx,
            "Symbol": pyscf_mol.atom_symbol(idx),
            "Charge": round(float(charges[idx]), 4)
        })
    return {
        "homo_ev": round(homo_ev, 3),
        "lumo_ev": round(lumo_ev, 3),
        "gap_ev": round(lumo_ev - homo_ev, 3),
        "charges": mulliken_list
    }
def run_autodock_vina(ligand_mol, protein_pdb_bytes, center, box_size):
    if not VINA_AVAILABLE:
        raise ImportError("AutoDock Vina or Meeko is not installed in this environment.")
    with tempfile.TemporaryDirectory() as tmpdir:
        protein_path = os.path.join(tmpdir, "protein.pdb")
        with open(protein_path, "wb") as f:
            f.write(protein_pdb_bytes)
        mol_3d = Chem.AddHs(ligand_mol)
        AllChem.EmbedMolecule(mol_3d, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol_3d)
        preparer = meeko.MoleculePreparation()
        preparer.prepare(mol_3d)
        pdbqt_string = preparer.write_pdbqt_string()
        ligand_path = os.path.join(tmpdir, "ligand.pdbqt")
        with open(ligand_path, "w") as f:
            f.write(pdbqt_string) 
        v = Vina(sf_name='vina')
        v.set_receptor(protein_path)
        v.set_ligand_from_file(ligand_path)
        v.compute_vina_maps(center=center, box_size=box_size)
        v.dock(exhaustiveness=8, n_poses=5)
        energies = v.energies()
        output_pdbqt = v.poses(n_poses=5)
        return energies, output_pdbqt
def run_openmm_simulation(pdb_bytes, steps=1000):
    if not OPENMM_AVAILABLE:
        raise ImportError("OpenMM is not installed in this environment.")
    with tempfile.TemporaryDirectory() as tmpdir:
        pdb_path = os.path.join(tmpdir, "input.pdb")
        with open(pdb_path, "wb") as f:
            f.write(pdb_bytes)
        pdb = openmm_app.PDBFile(pdb_path)
        forcefield = openmm_app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
        system = forcefield.createSystem(pdb.topology, nonbondedMethod=openmm_app.NoCutoff)
        integrator = openmm.LangevinMiddleIntegrator(300*openmm_unit.kelvin, 1/openmm_unit.picosecond, 0.002*openmm_unit.picoseconds)
        simulation = openmm_app.Simulation(pdb.topology, system, integrator)
        simulation.context.setPositions(pdb.positions)
        simulation.minimizeEnergy()
        simulation.step(steps)
        state = simulation.context.getState(getEnergy=True)
        potential_energy = state.getPotentialEnergy().value_in_unit(openmm_unit.kilojoules_per_mole)
        return potential_energy
# --- SIDEBAR: SIMULATION PARAMETERS ---
st.sidebar.header("Conformer & Physics Engine")
num_conformers = st.sidebar.slider("Conformer Count", 1, 20, 5)
force_field = st.sidebar.selectbox("Force Field", ["MMFF94", "MMFF94s", "UFF"])
max_iters = st.sidebar.number_input("Max Iterations", value=500, step=100)
random_seed = st.sidebar.number_input("ETKDG Seed", value=42)
st.sidebar.header("3D Render Settings")
render_style = st.sidebar.selectbox("Representation", ["ball_and_stick", "stick", "sphere", "line", "cross", "cartoon", "tube"])
show_surface = st.sidebar.checkbox("Render Surface", value=False)
surface_type = st.sidebar.selectbox("Surface Mesh", ["VDW", "SAS", "SES"], disabled=not show_surface)
surface_opacity = st.sidebar.slider("Surface Opacity", 0.1, 1.0, 0.65, disabled=not show_surface)
bg_color = st.sidebar.color_picker("Background Color", "#1e1e1e")
st.sidebar.header("Macromolecular Environment")
enable_protein = st.sidebar.checkbox("Load Target Protein PDB", value=False)
uploaded_pdb = None
if enable_protein:
    uploaded_pdb = st.sidebar.file_uploader("Upload Protein (.pdb)", type=["pdb"])
# --- MAIN DASHBOARD LAYOUT ---
col_canvas, col_viewer = st.columns([1, 1])
with col_canvas:
    st.subheader("2D Chemical Canvas")
    default_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"  # Aspirin
    edited_smiles = st_ketcher(value=default_smiles,height=500)
mol = None
pdb_data = None
mol_3d = None
with col_viewer:
    st.subheader("3D Interactive Viewport")
    if edited_smiles:
        mol = Chem.MolFromSmiles(edited_smiles)
        if mol is not None:
            mol_3d = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = int(random_seed)
            cids = AllChem.EmbedMultipleConfs(mol_3d, numConfs=num_conformers, params=params)
            if len(cids) > 0:
                selected_conf = st.selectbox("Active Conformer Index", list(range(len(cids))))
                if force_field.startswith("MMFF"):
                    AllChem.MMFFOptimizeMolecule(mol_3d, confId=selected_conf, maxIters=int(max_iters), mmffVariant=force_field)
                else:
                    AllChem.UFFOptimizeMolecule(mol_3d, confId=selected_conf, maxIters=int(max_iters))
                pdb_data = Chem.MolToPDBBlock(mol_3d, confId=selected_conf)
                viewer = py3Dmol.view(width=520, height=400)
                # Dynamic Style Resolver (Evaluated FIRST before loading models)
                if render_style == "ball_and_stick":
                    style_dict = {'stick': {'radius': 0.15}, 'sphere': {'scale': 0.25}}
                elif render_style == "cartoon":
                    if enable_protein and uploaded_pdb is not None:
                        style_dict = {'cartoon': {'color': 'spectrum'}}
                    else:
                        st.caption("ℹ️ Cartoon style requires a protein PDB. Falling back to Ball & Stick.")
                        style_dict = {'stick': {'radius': 0.15}, 'sphere': {'scale': 0.25}}
                elif render_style == "tube":
                    if enable_protein and uploaded_pdb is not None:
                        style_dict = {'tube': {'radius': 1.0, 'color': 'spectrum'}}
                    else:
                        style_dict = {'stick': {'radius': 0.35}}
                else:
                    style_dict = {render_style: {}}
                # Viewport Model & Representation Assignment
                if enable_protein and uploaded_pdb is not None:
                    protein_pdb_str = uploaded_pdb.getvalue().decode("utf-8")
                    viewer.addModel(protein_pdb_str, "pdb")
                    # Set cartoon/Tube on Protein (Model 0)
                    if render_style == "cartoon":
                        viewer.setStyle({'model': 0}, {'cartoon': {'color': 'spectrum'}})
                    elif render_style == "tube":
                        viewer.setStyle({'model': 0}, {'tube': {'radius': 0.8, 'color': 'spectrum'}})
                    else:
                        viewer.setStyle({'model': 0}, {'cartoon': {'color': 'spectrum'}})
                    # Set Ligand Style (Model 1)
                    viewer.addModel(pdb_data, "pdb")
                    viewer.setStyle({'model': 1}, {'stick': {'radius': 0.2}})
                else:
                    # Single small molecule handling
                    viewer.addModel(pdb_data, "pdb")
                    viewer.setStyle(style_dict)
                viewer.setBackgroundColor(bg_color)
                # Interactive 3D Hover Label (Element Name & Atom Index)
                viewer.setHoverable(
                    {},
                    True,
                    """function(atom, viewer, event, container) {
                        if(!atom.label) {
                            atom.label = viewer.addLabel(atom.elem + " (Atom #" + atom.serial + ")", {
                                position: {x: atom.x, y: atom.y, z: atom.z},
                                backgroundColor: '#111111',
                                fontColor: '#00FFCC',
                                fontSize: 13
                            });
                        }
                    }""",
                    """function(atom, viewer) {
                        if(atom.label) {
                            viewer.removeLabel(atom.label);
                            delete atom.label;
                        }
                    }"""
                )
                if show_surface and not enable_protein:
                    surf_map = {"VDW": py3Dmol.VDW, "SAS": py3Dmol.SAS, "SES": py3Dmol.SES}
                    viewer.addSurface(surf_map[surface_type], {'opacity': surface_opacity, 'color': 'white'})
                viewer.zoomTo()
                showmol(viewer, height=540, width=540)
            else:
                st.warning("Could not generate 3D coordinates for this structure.")
        else:
            st.error("Invalid SMILES structure.")
# --- EXTENDED ENTERPRISE TABS ---
if edited_smiles and mol is not None:
    st.divider()
    tab_nomen, tab_physchem, tab_admet, tab_alerts, tab_quantum, tab_docking, tab_md, tab_batch, tab_export = st.tabs([
        "Nomenclature & Identifiers",
        "Physicochemical", 
        "ADME & ML", 
        "PAINS Alerts", 
        "Quantum DFT",
        "AutoDock Vina",
        "OpenMM Dynamics",
        "Batch Virtual Screen",
        "Export Engine"
    ])
    with tab_nomen:
        st.markdown("##### Molecular Nomenclature & Chemical Descriptors")
        iupac_name = fetch_iupac_name(edited_smiles)
        inchi = Chem.MolToInchi(mol)
        inchikey = Chem.MolToInchiKey(mol)
        chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        st.info(f"**IUPAC Name:** `{iupac_name}`")
        n1, n2 = st.columns(2)
        with n1:
            st.text_input("Canonical SMILES", value=edited_smiles, disabled=True)
            st.text_input("InChI Key", value=inchikey, disabled=True)
        with n2:
            st.text_area("InChI Identifier", value=inchi, height=100, disabled=True)
            
        st.markdown(f"**Chiral / Stereocenters Detected:** `{len(chiral_centers)}`")
        if chiral_centers:
            chiral_df = pd.DataFrame(chiral_centers, columns=["Atom Index", "Configuration"])
            st.dataframe(chiral_df, use_container_width=True)
    with tab_physchem:
        st.markdown(f"**Formula:** `{rdMolDescriptors.CalcMolFormula(mol)}`")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Mol Wt", f"{Descriptors.MolWt(mol):.2f}")
        p2.metric("Exact Mass", f"{Descriptors.ExactMolWt(mol):.2f}")
        p3.metric("Heavy Atoms", mol.GetNumHeavyAtoms())
        p4.metric("Rotatable Bonds", Lipinski.NumRotatableBonds(mol))
        p5.metric("TPSA", f"{Descriptors.TPSA(mol):.2f} Å²")
    with tab_admet:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        qed_val = QED.qed(mol)
        esol_s = predict_esol_solubility(mol)
        lipinski = all([mw <= 500, logp <= 5, hbd <= 5, hba <= 10])
        veber = all([Lipinski.NumRotatableBonds(mol) <= 10, Descriptors.TPSA(mol) <= 140])
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("QED Score", f"{qed_val:.3f}")
        a2.metric("ESOL LogS", f"{esol_s:.2f}")
        a3.metric("Lipinski Ro5", "Pass" if lipinski else "Violation", delta="OK" if lipinski else "Fail")
        a4.metric("Veber Rules", "Pass" if veber else "Violation", delta="OK" if veber else "Fail")
    with tab_alerts:
        matches = pains_catalog.GetMatches(mol)
        if len(matches) == 0:
            st.success("No PAINS structural alerts detected.")
        else:
            st.error(f"Detected {len(matches)} PAINS Alert(s):")
            for entry in matches:
                st.warning(f"**Alert Description:** {entry.GetDescription()}")
    with tab_quantum:
        st.markdown("##### PySCF Density Functional Theory Engine (B3LYP/6-31G)")
        if not PYSCF_AVAILABLE:
            st.warning("PySCF package is not installed in this environment. DFT calculations are disabled.")
        else:
            if st.button("Run Quantum Calculations"):
                with st.spinner("Solving Self-Consistent Field (SCF)..."):
                    try:
                        qres = run_pyscf_dft(mol)
                        q1, q2, q3 = st.columns(3)
                        q1.metric("HOMO Energy", f"{qres['homo_ev']} eV")
                        q2.metric("LUMO Energy", f"{qres['lumo_ev']} eV")
                        q3.metric("HOMO-LUMO Gap", f"{qres['gap_ev']} eV")
                        st.dataframe(pd.DataFrame(qres["charges"]), use_container_width=True)
                    except Exception as err:
                        st.error(f"DFT Calculation Error: {str(err)}")
    with tab_docking:
        st.markdown("##### AutoDock Vina Binding Affinity Simulation")
        if not VINA_AVAILABLE:
            st.warning("AutoDock Vina feature is currently disabled because C++ bindings are not compiled in this deployment environment.")
        elif not enable_protein or uploaded_pdb is None:
            st.warning("Please check 'Load Target Protein PDB' in the sidebar and upload a valid `.pdb` file.")
        else:
            d1, d2, d3 = st.columns(3)
            cx = d1.number_input("Center X", value=0.0)
            cy = d2.number_input("Center Y", value=0.0)
            cz = d3.number_input("Center Z", value=0.0)
            
            if st.button("Execute AutoDock Vina"):
                with st.spinner("Computing Search Grids & Binding Poses..."):
                    try:
                        energies, output_pdbqt = run_autodock_vina(
                            mol, 
                            uploaded_pdb.getvalue(), 
                            center=[cx, cy, cz], 
                            box_size=[20.0, 20.0, 20.0]
                        )
                        st.success(f"Top Binding Affinity: {energies[0][0]:.2f} kcal/mol")
                        dock_df = pd.DataFrame(energies, columns=["Affinity (kcal/mol)", "RMSD lower bound", "RMSD upper bound"])
                        st.dataframe(dock_df, use_container_width=True)
                    except Exception as err:
                        st.error(f"Vina Execution Error: {str(err)}")

    with tab_md:
        st.markdown("##### OpenMM Molecular Dynamics Integration")
        if not OPENMM_AVAILABLE:
            st.warning("OpenMM framework is not installed in this environment.")
        elif not enable_protein or uploaded_pdb is None:
            st.warning("Upload a Target Protein PDB in the sidebar to run MD energy minimization.")
        else:
            md_steps = st.number_input("Integration Steps", value=500, step=100)
            if st.button("Run OpenMM Dynamics"):
                with st.spinner("Propagating Langevin Dynamics..."):
                    try:
                        pe = run_openmm_simulation(uploaded_pdb.getvalue(), steps=int(md_steps))
                        st.metric("System Potential Energy", f"{pe:.2f} kJ/mol")
                    except Exception as err:
                        st.error(f"OpenMM Simulation Failed: {str(err)}")

    with tab_batch:
        st.markdown("##### Multi-Compound High-Throughput Screening")
        uploaded_sdf = st.file_uploader("Upload Multi-Molecule SDF File", type=["sdf"])
        if uploaded_sdf is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sdf") as tmp_sdf:
                tmp_sdf.write(uploaded_sdf.getvalue())
                tmp_sdf_path = tmp_sdf.name
            
            suppl = Chem.SDMolSupplier(tmp_sdf_path)
            batch_results = []
            
            for idx, batch_mol in enumerate(suppl):
                if batch_mol is not None:
                    batch_results.append({
                        "ID": idx + 1,
                        "Formula": rdMolDescriptors.CalcMolFormula(batch_mol),
                        "Mol Wt": round(Descriptors.MolWt(batch_mol), 2),
                        "LogP": round(Descriptors.MolLogP(batch_mol), 2),
                        "ESOL LogS": round(predict_esol_solubility(batch_mol), 2),
                        "PAINS Alerts": len(pains_catalog.GetMatches(batch_mol)),
                        "Lipinski Ro5": all([
                            Descriptors.MolWt(batch_mol) <= 500,
                            Descriptors.MolLogP(batch_mol) <= 5,
                            Descriptors.NumHDonors(batch_mol) <= 5,
                            Descriptors.NumHAcceptors(batch_mol) <= 10
                        ])
                    })
            
            st.dataframe(pd.DataFrame(batch_results), use_container_width=True)
            os.remove(tmp_sdf_path)

    with tab_export:
        e1, e2 = st.columns(2)
        with e1:
            if pdb_data is not None and mol_3d is not None:
                st.download_button("Download PDB File", pdb_data, file_name="molecule.pdb", mime="chemical/x-pdb")
                st.download_button("Download MolBlock", Chem.MolToMolBlock(mol_3d), file_name="molecule.mol", mime="chemical/x-mdl-molfile")
        with e2:
            st.code(edited_smiles, language="text")

# --- CUSTOM CSS INJECTION FOR CONTAINER BORDER-RADIUS ---
st.markdown("""
    <style>
    /* Round corners for the 3D Py3Dmol iframe (stmol) */
    iframe[title="stmol.showmol"] {
        border-radius: 16px !important;
        border: 1px solid #333333 !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
        border-bottom-left-radius: 16px;
border-bottom-right-radius: 16px;
    }
    
    /* Round corners for the 2D Ketcher iframe canvas */
    iframe[title="streamlit_ketcher.ketcher"] {
        border-radius: 16px !important;
        border: 1px solid #333333 !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
        border-bottom-left-radius: 16px;
border-bottom-right-radius: 16px;
    }
    
    /* Fallback target for generic iframe wrappers inside canvas columns */
    [data-testid="stColumn"] iframe {
        border-radius: 16px !important;
        border-bottom-left-radius: 16px;
border-bottom-right-radius: 16px;
    }
    
    </style>
""", unsafe_allow_html=True)