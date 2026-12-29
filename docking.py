"""Docking engine for Research 6: prepares molecules and runs AutoDock Vina.

run_job() is called inside a worker process, so several docking jobs can run
at the same time. Imports are done inside functions to keep worker start-up light.
"""
import os
import subprocess
import tempfile


def prep_ligand(smiles=None, molblock=None):
    """Turn a SMILES string or mol block into a 3D ligand in PDBQT format."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = Chem.MolFromMolBlock(molblock) if molblock else Chem.MolFromSmiles(smiles or "")
    if mol is None:
        raise ValueError("The molecule could not be read. Check the SMILES or file.")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=42) != 0:
        raise ValueError("Could not build 3D coordinates for this molecule.")
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass  # keep the embedded geometry if MMFF has no parameters
    setups = MoleculePreparation().prepare(mol)
    pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError("Ligand preparation failed: %s" % err)
    return pdbqt


def _xyz(line):
    return float(line[30:38]), float(line[38:46]), float(line[46:54])


def find_box(pdb_text, box_edge=22.0, pad=10.0, max_edge=80.0):
    """Pick the docking box.

    If the structure has a co-crystallised ligand, centre on the largest one.
    Otherwise fall back to blind docking over the whole protein.
    Returns (center, size, mode).
    """
    protein, hets = [], {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM"):
            protein.append(_xyz(line))
        elif line.startswith("HETATM"):
            res = line[17:20].strip()
            if res in ("HOH", "WAT", "NA", "CL", "K", "MG", "ZN", "CA", "SO4", "PO4", "GOL", "EDO"):
                continue
            key = (res, line[21], line[22:26])
            hets.setdefault(key, []).append(_xyz(line))
    if not protein:
        raise ValueError("The structure has no protein atoms.")
    best = max(hets.values(), key=len) if hets else None
    if best and len(best) >= 8:
        n = len(best)
        center = [sum(p[i] for p in best) / n for i in range(3)]
        return center, [box_edge] * 3, "site (around co-crystallised ligand)"
    lo = [min(p[i] for p in protein) for i in range(3)]
    hi = [max(p[i] for p in protein) for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    size = [min(hi[i] - lo[i] + pad, max_edge) for i in range(3)]
    return center, size, "blind (whole protein)"


def prep_receptor(pdb_text, workdir):
    """Strip waters and ligands, add hydrogens and charges, write receptor PDBQT."""
    clean = os.path.join(workdir, "clean.pdb")
    with open(clean, "w") as f:
        f.write("\n".join(l for l in pdb_text.splitlines() if l.startswith("ATOM")) + "\nEND\n")
    out = os.path.join(workdir, "receptor.pdbqt")
    cmd = ["obabel", clean, "-O", out, "-xr", "-p", "7.4"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not os.path.exists(out):
        raise ValueError("Receptor preparation failed: %s" % proc.stderr[-300:])
    return out


def run_job(payload):
    """Dock one ligand against one target. Returns a dict with score and best poses."""
    from vina import Vina

    cpus = int(payload.get("cpus", 1))
    with tempfile.TemporaryDirectory() as tmp:
        ligand = prep_ligand(payload.get("smiles"), payload.get("molblock"))
        center, size, mode = find_box(payload["pdb_text"])
        receptor = prep_receptor(payload["pdb_text"], tmp)
        exhaustiveness = int(payload.get("exhaustiveness", 8))
        if mode.startswith("blind"):
            exhaustiveness = max(exhaustiveness, 16)  # bigger search space needs more effort
        v = Vina(sf_name="vina", cpu=cpus, seed=42, verbosity=0)
        v.set_receptor(receptor)
        v.set_ligand_from_string(ligand)
        v.compute_vina_maps(center=center, box_size=size)
        v.dock(exhaustiveness=exhaustiveness, n_poses=9)
        energies = v.energies(n_poses=9)
        return {
            "score": float(energies[0][0]),  # kcal/mol, more negative is better
            "pose": v.poses(n_poses=9),
            "mode": mode,
            "center": [round(c, 2) for c in center],
            "size": [round(s, 1) for s in size],
        }
