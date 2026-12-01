"""只用冻结首式运行公开 DiffMS 结构预训练解码器。"""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
ASSET_SLUG = "enveda-075-diffms-v3-public-asset-audit"
FREEZE_SLUG = "enveda-075-diffms-mb110-freeze"
SOURCE = "6d62bbe8a72469e55f923a34f20c1370ddc56fcc"
SOURCE_PIN = "96f99fe6984ad333a1cb1780a844bf38517051c8294bb7dc7947be3acd6d6c28"
DECODER_PIN = "cbdd227fed2ae2b6d5bd1bf7dfb80442b2bbaf238256e35dbb35e8737aa6c87d"
ROSTER_PIN = "815cdd07e8f7ed7a2a99c53c38b78e5b9ea7f1cc03149dbcea82598fe057d11b"
PILOT_CASES = 8
DRAWS = 8
ELEMENTS = ("C", "O", "P", "N", "S", "Cl", "F", "H")


def mounted(slug, name):
    paths = {path.resolve() for path in INPUT.rglob(name) if slug in path.parts}
    path, = paths
    return path


def file_pin(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if file_pin(path) != expected:
        raise ValueError(f"Unexpected pinned artifact: {path.name}")
    return path


def dependencies():
    modules = {"torch_geometric": "torch-geometric==2.7.0", "omegaconf": "omegaconf==2.3.0",
               "pytorch_lightning": "pytorch-lightning==2.6.0"}
    missing = [requirement for mod, requirement in modules.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *missing], check=True)
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    tags = set(sys_tags())
    wheels = {path.resolve() for path in INPUT.rglob("rdkit-2026.3.3-*.whl")
              if tags & parse_wheel_filename(path.name)[3]}
    wheel, = wheels
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)


def decoder_bundle(scratch):
    import torch

    archive = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
    with tarfile.open(archive) as source:
        source.extractall(scratch, filter="data")
    repo = scratch / f"DiffMS-{SOURCE}"
    sys.path[:0] = [str(repo), str(repo / "src")]

    from omegaconf import OmegaConf
    from src.analysis.visualization import MolecularVisualization
    from src.datasets.abstract_dataset import ATOM_TO_VALENCY, ATOM_TO_WEIGHT
    from src.diffusion.extra_features import ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.diffusion.noise_schedule import MarginalUniformTransition
    from src.diffusion_model_fp2mol import FP2MolDenoisingDiffusion

    checkpoint = scratch / "decoder.ckpt"
    archive = mounted(ASSET_SLUG, "diffms_checkpoints.tar.gz")
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if member.name != "checkpoints/decoder.ckpt":
                continue
            with tar.extractfile(member) as source, checkpoint.open("wb") as target:
                while chunk := source.read(4 * 1024 * 1024):
                    target.write(chunk)
            break
    state = torch.load(check(checkpoint, DECODER_PIN), map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    if len(state) != 305 or set(name.split(".")[0] for name in state) != {"model", "noise_schedule"}:
        raise ValueError("Only the pure structure-pretraining decoder is admissible")
    model_conf = OmegaConf.load(repo / "configs/model/model_default.yaml")
    dataset_conf = OmegaConf.load(repo / "configs/dataset/fp2mol.yaml")
    config = OmegaConf.create({"model": OmegaConf.to_container(model_conf), "dataset": OmegaConf.to_container(dataset_conf),
                             "general": {"name": "mb110_formula_only", "val_samples_to_generate": 1,
                                         "test_samples_to_generate": 1, "log_every_steps": 1}})
    weights = {index: ATOM_TO_WEIGHT.get(atom, 0) for index, atom in enumerate(ELEMENTS)}
    info = SimpleNamespace(
        input_dims={"X": 16, "E": 5, "y": 2061}, output_dims={"X": 8, "E": 5, "y": 2048},
        nodes_dist=None, remove_h=False, atom_decoder=ELEMENTS, atom_weights=weights,
        max_weight=max(weights.values()), valencies=[ATOM_TO_VALENCY.get(atom, 0) for atom in ELEMENTS],
        max_n_nodes=149, node_types=torch.ones(8), edge_types=torch.tensor([1., 0., 0., 0., 0.]),
    )
    model = FP2MolDenoisingDiffusion(config, info, None, MolecularVisualization(False, info),
                                  ExtraFeatures("all", info), ExtraMolecularFeatures(info))
    if not torch.equal(model.noise_schedule.betas, state["noise_schedule.betas"]):
        raise ValueError("Author checkpoint did not match the released 500-step cosine schedule")
    model.load_state_dict(state, strict=True)
    # The sampler keeps the conditioning fingerprint fixed and uses only the X/E transitions.
    model.transition_model = MarginalUniformTransition(model.limit_dist.X, model.limit_dist.E, y_classes=0)
    return model.eval()


def formula_graph(formula, fingerprint):
    import torch
    from torch_geometric.data import Data

    counts = {element: int(count or 1) for element, count in re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)?", formula)}
    indices = [index for index, element in enumerate(ELEMENTS) if element != "H" for _ in range(counts.get(element, 0))]
    if len(indices) < 2 or len(indices) > 149:
        raise ValueError("Heavy-atom count outside the public diffusion implementation")
    return Data(x=torch.nn.functional.one_hot(torch.tensor(indices), 8).float(),
                edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 5)),
                y=fingerprint.unsqueeze(0))


def rank(molecules, formula):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit.Chem.MolStandardize import rdMolStandardize

    tautomer = rdMolStandardize.TautomerEnumerator()
    counts, first_smiles = Counter(), {}
    valid, exact = 0, 0
    for mol in molecules:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
            if len(Chem.GetMolFrags(mol)) != 1 or any(atom.GetFormalCharge() for atom in mol.GetAtoms()):
                continue
            valid += 1
            if CalcMolFormula(mol) != formula:
                continue
            exact += 1
            literal = Chem.MolToSmiles(mol, isomericSmiles=False)
            key = Chem.MolToInchiKey(tautomer.Canonicalize(Chem.MolFromSmiles(literal)))[:14]
            if len(key) == 14:
                counts[key] += 1
                first_smiles.setdefault(key, literal)
        except (ValueError, RuntimeError):
            continue
    return {"valid_connected": valid, "exact_formula": exact,
            "candidates": [first_smiles[key] for key, _ in counts.most_common()]}


def main():
    dependencies()
    import torch
    from rdkit import RDLogger, rdBase
    from torch_geometric.data import Batch

    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Candidate filtering must use frozen competition RDKit")
    roster_path = check(mounted(FREEZE_SLUG, "diffms_mb110_roster.json"), ROSTER_PIN)
    roster = json.loads(roster_path.read_bytes())
    if len(roster) != 98:
        raise ValueError("Unexpected frozen MB110 formula set")
    selected = sorted(roster, key=lambda key: hashlib.sha256(key.encode()).digest())[:PILOT_CASES]
    results, start = {}, time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        model = decoder_bundle(Path(tmp))
        for mid in selected:
            formula = roster[mid]["formula"]
            seed = int.from_bytes(hashlib.sha256(mid.encode()).digest()[:4], "big")
            blank = torch.zeros(2048)
            shuffled = torch.zeros_like(blank)
            shuffled[torch.randperm(2048, generator=torch.Generator().manual_seed(seed))[:32]] = 1
            record = {}
            for arm, fp in (("formula_only", blank), ("random_32_bits", shuffled)):
                torch.manual_seed(seed)
                batch = Batch.from_data_list([formula_graph(formula, fp) for _ in range(DRAWS)])
                with torch.inference_mode():
                    molecules = model.sample_batch(batch)
                record[arm] = rank(molecules, formula)
            results[mid] = record
            print(f"{mid}: exact-formula draws {record['formula_only']['exact_formula']}/{record['random_32_bits']['exact_formula']}", flush=True)
    result_path = OUTPUT / "diffms_fp2mol_pilot_predictions.json"
    result_path.write_text(json.dumps(results, sort_keys=True) + "\n")
    report = {"cases": len(results), "draws_per_case_per_arm": DRAWS, "device": "CPU", "seconds": time.perf_counter() - start,
              "predictions_sha256": file_pin(result_path), "decoder_sha256": DECODER_PIN, "formula_roster_sha256": ROSTER_PIN,
              "rdkit": rdBase.rdkitVersion, "torch": torch.__version__, "labels_mounted": False,
              "transition": "Appendix C.2 empty-edge prior; 149-node upper bound used as scale because the weights omit training data statistics",
              "totals": {arm: {key: sum(row[arm][key] for row in results.values()) for key in ("valid_connected", "exact_formula")}
                         for arm in ("formula_only", "random_32_bits")}}
    (OUTPUT / "diffms_fp2mol_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
