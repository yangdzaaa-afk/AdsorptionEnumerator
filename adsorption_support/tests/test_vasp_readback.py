"""Real parser on synthetic XML. No fixture is scientific DFT validation data."""

from copy import deepcopy
import hashlib
import json

from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem

from adsorption_support.reference_validation import ReferenceMatcher, audit_dft_results, independent_input_identity
from adsorption_support.vasp_readback import qualify_dft_result, read_vasp_result


def synthetic_run(directory, *, nsw=10, ibrion=2, force=.01, selective=None, ml=False, skew=False):
    """Minimal valid XML written solely to exercise pymatgen's actual parser."""
    directory.mkdir()
    slab = Structure(Lattice([[8, 0, 0], [4 if skew else 0, 10, 0], [0, 0, 20]]),
                     ["Cu", "H"], [[0, 0, .25], [0, 0, .35]])
    if selective is not None:
        slab.add_site_property("selective_dynamics", selective)
    Poscar(slab).write_file(directory / "POSCAR")
    Poscar(slab).write_file(directory / "CONTCAR")
    structure = '''<structure name="{name}"><crystal><varray name="basis">
      <v>8 0 0</v><v>0 10 0</v><v>0 0 20</v></varray></crystal>
      <varray name="positions"><v>0 0 .25</v><v>0 0 .35</v></varray></structure>'''
    if skew:
        structure = structure.replace("<v>0 10 0</v>", "<v>4 10 0</v>")
    energy = '<energy><i name="e_fr_energy">-10</i><i name="e_wo_entrp">-10</i><i name="e_0_energy">-10</i></energy>'
    parameters = f'''<i name="NSW" type="int">{nsw}</i><i name="IBRION" type="int">{ibrion}</i>
      <i name="ISIF" type="int">2</i><i name="NELM" type="int">60</i>
      <i name="EDIFF">1e-6</i><i name="EDIFFG">-.05</i>
      <i name="ML_LMLFF" type="logical">{'T' if ml else 'F'}</i>'''
    xml = f'''<?xml version="1.0"?><modeling>
      <generator><i name="version" type="string">synthetic-fixture</i></generator>
      <incar>{parameters}</incar><parameters>{parameters}</parameters>
      <kpoints><generation param="Gamma"><v name="divisions">1 1 1</v>
      <v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>
      <varray name="weights"><v>1</v></varray></kpoints>
      <atominfo><array name="atoms"><set><rc><c>Cu</c><c>1</c></rc><rc><c>H</c><c>2</c></rc></set></array>
      <array name="atomtypes"><set><rc><c>1</c><c>Cu</c><c>1</c><c>1</c><c>synthetic Cu</c></rc>
      <rc><c>1</c><c>H</c><c>1</c><c>1</c><c>synthetic H</c></rc></set></array></atominfo>
      {structure.format(name='initialpos')}<calculation>{energy}
      <scstep>{energy}</scstep><scstep>{energy}</scstep>{structure.format(name='ionic')}
      <varray name="forces"><v>0 0 0</v><v>{force} 0 0</v></varray></calculation>
      {structure.format(name='finalpos')}</modeling>'''
    (directory / "vasprun.xml").write_text(xml, encoding="utf-8")
    return hashlib.sha256((directory / "POSCAR").read_bytes()).hexdigest()


def read(directory, digest):
    return read_vasp_result(directory, candidate_id="fixture-1", expected_input_sha256=digest, synthetic=True)


def test_real_xml_parser_returns_geometry_energy_constraints_and_explicit_fixture_exclusion(tmp_path):
    directory = tmp_path / "run"
    digest = synthetic_run(directory)
    row = read(directory, digest)
    assert not row["errors"]
    assert row["status"] == "numerically_relaxed" and row["numerically_relaxed"]
    assert row["electronic_converged"] and row["lineage_verified"]
    assert row["energy_eV"] == -10 and row["max_active_force_eV_A"] == .01
    assert row["cost"]["cpu_seconds"] is None
    review = {"source_kind": "existing_dft_calculation", "method_sha256": row["method_sha256"],
              "identity_preserved": True, "constraints_reviewed": True, "method_comparable": True,
              "adsorption_state_reviewed": True, "reviewed_by": "fixture only", "evidence": "synthetic test"}
    assert not qualify_dft_result(row, review)["eligible"]
    assert "合成夹具" in "".join(qualify_dft_result(row, review)["reasons"])
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("nsw,ibrion,force,ml", [(0, -1, .001, False), (10, 0, .001, False),
    (10, 2, .5, False), (10, 2, .001, True)])
def test_static_md_large_forces_and_mlff_are_not_qualified_relaxations(tmp_path, nsw, ibrion, force, ml):
    directory = tmp_path / "run"
    digest = synthetic_run(directory, nsw=nsw, ibrion=ibrion, force=force, ml=ml)
    row = read(directory, digest)
    assert not row["numerically_relaxed"]


def test_only_active_force_components_count_and_fully_fixed_geometry_is_not_relaxation(tmp_path):
    for name, mask, expected in [("partial", [[False] * 3, [False, True, True]], True),
                                 ("fixed", [[False] * 3, [False] * 3], False)]:
        directory = tmp_path / name
        digest = synthetic_run(directory, force=10., selective=mask)
        assert read(directory, digest)["numerically_relaxed"] is expected


def test_partial_constraints_on_skew_cell_follow_lattice_directions(tmp_path):
    directory = tmp_path / "run"
    digest = synthetic_run(directory, force=1., skew=True, selective=[[False] * 3, [False, True, False]])
    row = read(directory, digest)
    assert row["max_active_force_eV_A"] == pytest.approx(4 / (116 ** .5))
    assert not row["numerically_relaxed"]


def test_contcar_only_truncated_xml_and_input_hash_mismatch_remain_unqualified(tmp_path):
    directory = tmp_path / "run"
    digest = synthetic_run(directory)
    xml = directory / "vasprun.xml"
    xml.unlink()
    row = read(directory, digest)
    assert row["status"] == "geometry_only" and row["electronic_converged"] is None
    assert row["final_structure"] and not row["numerically_relaxed"]
    xml.write_text("<modeling><calculation>", encoding="utf-8")
    assert read(directory, digest)["status"] == "read_failed"
    # A valid parse cannot establish candidate lineage with the wrong hash.
    other = tmp_path / "other"
    synthetic_run(other)
    assert not read(other, "0" * 64)["lineage_verified"]


def test_inconsistent_contcar_and_absent_energy_are_reported_without_false_acceptance(tmp_path):
    directory = tmp_path / "run"
    digest = synthetic_run(directory)
    final = Poscar.from_file(directory / "CONTCAR", check_for_potcar=False).structure
    final.translate_sites([1], [0, 0, .1], frac_coords=False)
    Poscar(final).write_file(directory / "CONTCAR")
    result = read(directory, digest)
    assert result["CONTCAR_matches_xml"] is False and not result["numerically_relaxed"]
    xml = directory / "vasprun.xml"
    xml.write_text(xml.read_text(encoding="utf-8").replace("-10", "nan"), encoding="utf-8")
    result = read(directory, digest)
    assert result["status"] == "read_failed" and result["energy_eV"] is None
    json.dumps(result, allow_nan=False)


def test_generation_and_dft_share_independent_input_identity(tmp_path):
    directory = tmp_path / "run"
    synthetic_run(directory)
    source = directory / "POSCAR"
    assert independent_input_identity(source, "CO") == independent_input_identity(source, "OC")
    assert independent_input_identity(source, "CO")["input_sha256"] != independent_input_identity(source, "O")["input_sha256"]


def test_interface_match_checks_hydrogen_and_substrate_under_the_same_operation():
    slab = Structure(Lattice.orthorhombic(8, 10, 20), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    molecule = Molecule(["O", "H"], [[0, 0, 7], [1, 0, 7]])
    matcher = ReferenceMatcher(slab, molecule, heavy_only=False)
    assert matcher.matches_interface(molecule.cart_coords + [8, 0, 0], slab.cart_coords, slab.cart_coords)
    changed = molecule.cart_coords.copy()
    changed[1, 2] += .8
    assert matcher.matches_interface(changed, slab.cart_coords, slab.cart_coords) is None
    assert matcher.matches_interface(molecule.cart_coords, slab.cart_coords + [0, 0, .5], slab.cart_coords) is None


def dataset(tmp_path):
    run = tmp_path / "run"
    digest = synthetic_run(run)
    slab = Structure(Lattice.orthorhombic(8, 10, 20), ["Cu"], [[0, 0, .25]])
    Poscar(slab).write_file(tmp_path / "clean")
    graph = Chem.MolFromSmiles("[H]", sanitize=False)
    graph.UpdatePropertyCache(strict=False)
    entry = {"id": "reference", "candidate_id": "synthetic", "directory": "run",
             "expected_input_sha256": digest, "synthetic": True, "review": {}}
    case = {"id": "fixture", "split": "holdout", "input_kind": "independent_slab_smiles",
            "clean_slab": "clean", "clean_slab_sha256": hashlib.sha256((tmp_path / "clean").read_bytes()).hexdigest(),
            "adsorbate_smiles": "[H]", "adsorbate_molblock": Chem.MolToMolBlock(graph),
            "substrate_indices": [0], "adsorbate_indices": [1],
            "basin_definition_evidence": "synthetic test only", "reference_basins": [entry],
            "selections": [{"strategy": "fixture", "seed": 17, "raw_pose_budget": 20,
                            "input_sha256": "unverified", "attempts": [deepcopy(entry)]}]}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"schema_version": "adsorption-dft-benchmark-1", "cases": [case]}), encoding="utf-8")
    return path, case


def test_readback_preserves_holdout_reference_denominator_failures_and_unknown_cost(tmp_path):
    path, _ = dataset(tmp_path)
    result = audit_dft_results(path, ks=(1, 5))
    row = result["cases"][0]
    assert row["split"] == "holdout" and row["declared_reference_basins"] == 1
    assert not row["reference_qualification_complete"]
    assert not result["DFT_basin_recall_measured"] and result["new_DFT_calculations"] == 0
    for metric in row["selections"][0]["metrics"]:
        assert metric["recall"] is None and metric["low_energy_reference_denominator"] is None
        assert metric["attempts_returned"] == 1 and metric["unknown_cpu_cost_attempts"] == 1
    json.dumps(result, allow_nan=False)


def test_duplicate_selected_candidates_and_overlapping_roles_cannot_inflate_fixed_budget(tmp_path):
    path, case = dataset(tmp_path)
    case["selections"][0]["attempts"] *= 2
    path.write_text(json.dumps({"schema_version": "adsorption-dft-benchmark-1", "cases": [case]}), encoding="utf-8")
    with pytest.raises(ValueError, match="编号重复"):
        audit_dft_results(path)
    case["substrate_indices"] = [1]
    with pytest.raises(ValueError):
        case["adsorbate_indices"] = [1]
        path.write_text(json.dumps({"schema_version": "adsorption-dft-benchmark-1", "cases": [case]}), encoding="utf-8")
        audit_dft_results(path)
