"""Bounded feedback replacement, recursive constrained proposals and frozen lineage."""

from copy import deepcopy
import json
from pathlib import Path
import threading

from ase.build import fcc111
import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem
from scipy.spatial.distance import pdist

from adsorption_support.binding import LocalSearchFrontier, replay_local_coords
from adsorption_support.equivalence import StratifiedStructuralNovelty
from adsorption_support.orientation import rigid_orientation
from adsorption_support.provenance import file_identity, freeze_selection, verify_selection_lineage
from adsorption_support.geometry import SamplingOptions, NOVELTY_POLICIES, NOVELTY_ARCHIVES, LOCAL_SEARCH_POLICIES
from adsorption_support.task_store import cli_argv
from adsorption_support.search_benchmark import materialize_suite
from adsorption_support.tests import test_progressive_pipeline as pipeline_cases
from adsorption_support.tests.test_search_comparison import comparison
from adsorption_support.tests.test_single_point import geometric_run


program = pipeline_cases.program


def stress_interface():
    slab = Structure(Lattice.orthorhombic(1000, 1200, 10000), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    molecule = Molecule(["O"], [[0, 0, 7]])
    return slab, molecule


def test_more_than_512_novel_representatives_keep_feedback_and_bounded_storage():
    slab, molecule = stress_interface()
    archive = StratifiedStructuralNovelty(slab, molecule)
    for index in range(640):
        result = archive.observe([[0, 0, 7 + index * .6]], candidate_id=index)
        assert result["credit"] == (1. if index == 0 else .5)
    summary = archive.summary()
    assert summary["archive_size"] == 512 and summary["replacements"] == 128
    assert summary["partition_sizes"] == [512]
    assert summary["topology_history_size"] <= summary["topology_history_limit"]
    latest = np.array([[0, 0, 7 + 639 * .6]])
    assert archive.observe(latest + slab.lattice.matrix[0])["credit"] == 0
    assert sum(len(v) for v in archive.equivalence._fingerprint_buckets.values()) == 512


def test_contact_partitions_protect_small_family_and_canonicalize_coherent_images():
    slab, molecule = stress_interface()
    archive = StratifiedStructuralNovelty(slab, molecule, limit=8)
    edge = {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0], "contact_type": "single_center"}
    weak = [dict(edge, contact_class="weak")]
    archive.observe([[0, 0, 7]], weak, candidate_id="minority")
    for index in range(25):
        archive.observe([[0, 0, 9 + index]], [edge], candidate_id=index)
    assert archive.observe([[0, 0, 7]], weak)["credit"] == 0
    assert archive.summary()["partition_sizes"] == [1, 7]
    shifted = [dict(edge, image=[1, 0, 0])]
    assert archive._topology_key([edge], "top") == archive._topology_key(shifted, "top")
    assert archive.observe([[1000, 0, 40]], shifted)["credit"] == .5


def parent_pose():
    coords = np.array([[0., 0., 3.], [3., .4, 4.], [1., 2., 5.]])
    return {"coords": coords, "normal": np.array([0., 0., 1.]), "flags": [], "reason": None,
            "mode": {"kind": "single", "anchors": (0,)}, "contacts": [],
            "orientation": rigid_orientation(np.eye(3), [0, 0, 0], [0, 0, 0], np.eye(3))}


def test_reviewed_children_become_parents_at_smaller_scales_and_depth_is_bounded():
    original = parent_pose()
    queue = LocalSearchFrontier(max_depth=3, limit=4, per_stream_limit=4)
    parent = original
    for depth in range(3):
        assert queue.add(0, parent, depth)
        # Isolate this parent to check its exact scale and replay contract.
        for key in list(queue.parents):
            if key != depth:
                _, generator = queue.parents.pop(key)
                generator.close()
        child = queue.next(0)
        proposal = child["local_proposal"]
        assert proposal["generation"] == depth + 1
        assert proposal["rotation_scale_degrees"] == 24. / 2 ** depth
        np.testing.assert_allclose(replay_local_coords(parent["coords"], proposal), child["coords"], atol=1e-12)
        np.testing.assert_array_equal(child["coords"][0], original["coords"][0])
        np.testing.assert_allclose(pdist(child["coords"]), pdist(original["coords"]), atol=1e-12)
        parent = child
    assert not queue.add(0, parent, 99)
    flagged = parent_pose()
    flagged["flags"] = ["expected_contact_long"]
    assert not queue.add(0, flagged, 100)
    assert queue.summary()["child_parents_enqueued"] == 2
    queue.close()
    assert queue.summary()["remaining_parent_count"] == 0


def test_parent_queue_capacity_is_global_and_per_stream():
    queue = LocalSearchFrontier(limit=5, per_stream_limit=2)
    for cid in range(50):
        assert queue.add(cid % 3, parent_pose(), cid)
        assert len(queue.parents) <= 5
        assert all(sum(si == stream for si, _ in queue.parents.values()) <= 2 for stream in range(3))
    assert queue.summary()["parents_evicted"] > 0
    queue.close()


def test_freeze_selection_binds_order_source_bytes_and_generation_ledger(tmp_path):
    run = geometric_run(tmp_path / "run")
    output = tmp_path / "selection.json"
    metadata = json.loads((Path(run["output"]) / "metadata.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    ids = [r["candidate_id"] for r in rows if r.get("file")][:2]
    assert len(ids) == 2
    frozen = freeze_selection(run["output"], ids, output, selection_policy="explicit_test_order")
    reference = {"path": str(output), "sha256": file_identity(output)["sha256"]}
    attempts = [{"candidate_id": r["candidate_id"], "expected_input_sha256": r["expected_input_sha256"]} for r in frozen["entries"]]
    assert verify_selection_lineage(reference, attempts)["verified"]
    assert not verify_selection_lineage(reference, list(reversed(attempts)))["verified"]
    changed = deepcopy(attempts)
    changed[0]["expected_input_sha256"] = "0" * 64
    assert not verify_selection_lineage(reference, changed)["verified"]
    source = Path(frozen["entries"][0]["source_file"]["path"])
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert not verify_selection_lineage(reference, attempts)["verified"]


def test_twelve_case_suite_freezes_multiconformer_multidentate_and_non_ontop_inputs(tmp_path):
    path = materialize_suite(tmp_path / "suite")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["cases"]) == len({c["case_id"] for c in data["cases"]}) == 12
    assert {c["split"] for c in data["cases"]} == {"development", "holdout"}
    assert any(c["sampling"]["conformers"] >= 3 and c["sampling"]["max_denticity"] == 2 for c in data["cases"])
    tool = comparison()
    for case in data["cases"]:
        assert file_identity(path.parent / case["poscar"])["sha256"] == case["slab_sha256"]
        hashes = set()
        for strategy in tool.STRATEGIES:
            options, frozen, digest = tool.case_configuration(case, strategy, 128)
            assert options["conformers"] == case["sampling"]["conformers"]
            assert options["max_denticity"] == case["sampling"]["max_denticity"]
            assert list(frozen["site_types"]) == ["ontop", "bridge"]
            hashes.add(digest)
        assert len(hashes) == 1


def test_multiscale_pipeline_shares_budget_and_certifies_source_files(program, tmp_path):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(3, 3, 3), vacuum=10.))
    poscar = tmp_path / "POSCAR"
    Poscar(slab).write_file(poscar)
    options = pipeline_cases.parameters(novelty_policy="structural", novelty_archive="stratified", local_refinement=True,
        local_search_policy="multiscale", max_candidates=64, budget_per_stratum=64, distance_scales=[1.])
    result = program.generate(poscar, "smiles:O", tmp_path / "out", offline=True, optimize=False, make_plot=False,
                              seed=17, site_types=["ontop"], options=options, log=lambda _: None)
    metadata, rows = pipeline_cases.read_result(result)
    assert metadata["scientific_defaults_version"] == "periodic-adaptive-structural-search-1.1+quality-1"
    assert metadata["adaptive_search"]["sampled"] == result["stats"]["sampled"] == 64
    assert len({r["sampled_id"] for r in rows}) == 64
    assert metadata["local_refinement"]["frontier"]["child_parents_enqueued"] > 0
    assert metadata["local_refinement"]["frontier"]["peak_parent_count"] <= 32
    for row in rows:
        if row.get("file"):
            assert file_identity(Path(result["output"]) / row["file"])["sha256"] == row["source_file_sha256"]


def test_cancellation_interrupts_real_internal_torsion_residuals_without_issuing_a_pose(monkeypatch):
    from rdkit.Chem import AllChem
    from adsorption_support import flexible
    graph = Chem.AddHs(Chem.MolFromSmiles("OCCO"))
    assert AllChem.EmbedMolecule(graph, randomSeed=17) == 0
    coords = np.asarray(graph.GetConformer().GetPositions()) + [0, 0, 4]
    slab = Structure(Lattice.cubic(12), ["Cu", "Cu"], [[0, 0, 0], [3, 0, 0]], coords_are_cartesian=True)
    contacts = [{"molecule_index": i, "surface_index": j, "image": [0, 0, 0], "target_distance": 2.}
                for i, j in ((0, 0), (3, 1))]
    cancel, diagnostics = threading.Event(), {}
    original = flexible.least_squares

    def interrupted(fun, initial, **kwargs):
        fun(initial)
        cancel.set()
        return original(fun, initial, **kwargs)

    monkeypatch.setattr(flexible, "least_squares", interrupted)
    with pytest.raises(InterruptedError, match="拟合已取消"):
        flexible.fit_contact_torsions(coords, graph, contacts, slab, [0, 0, 1],
            cancel_event=cancel, diagnostics=diagnostics)
    assert diagnostics["torsion_residual_evaluations"] >= 2
    assert diagnostics["torsion_cancel_checks_triggered"] == 1
    assert "torsion_improved" not in diagnostics


def test_chinese_experiment_snapshot_has_canonical_cli_and_python_values(program):
    values = {"search_strategy": "adaptive", "novelty_policy": NOVELTY_POLICIES["structural"],
              "novelty_archive": NOVELTY_ARCHIVES["stratified"], "local_refinement": True,
              "local_search_policy": LOCAL_SEARCH_POLICIES["multiscale"], "local_max_depth": 2}
    options = SamplingOptions.from_dict(values)
    assert options.novelty_policy == "structural" and options.novelty_archive == "stratified"
    replay = program.cli_settings(program.parser().parse_args(cli_argv({"options": values})[2:]))
    assert replay["options"]["local_search_policy"] == "multiscale"
    assert replay["options"]["local_max_depth"] == 2 and replay["options"]["local_refinement"] is True
