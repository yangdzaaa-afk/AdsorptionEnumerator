"""Scientific and lifecycle checks for the offline embedded molecule editor."""
import hashlib
from http.client import HTTPConnection
import json

import numpy as np
import pytest
from rdkit import Chem

from adsorption_support import ketcher_runtime as runtime
from adsorption_support.drawing_chemistry import drawing_from_source, graph_from_drawing, save_drawing
from adsorption_support.ketcher_bridge import KetcherSession
from adsorption_support.ketcher_chemistry import checked_payload, from_ketcher, initial_payload


def ket(count=1):
    return json.dumps({"root": {"nodes": [{"$ref": "mol0"}] * count},
                       "mol0": {"type": "molecule"}})


def request(smiles="c1ccccc1"):
    graph = Chem.MolFromSmiles(smiles)
    return {"ket": ket(), "molblock": Chem.MolToMolBlock(graph, forceV3000=True), "spin": ""}


def chemical_identity(graph):
    graph = Chem.RemoveHs(Chem.Mol(graph))
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(graph, isomericSmiles=True)


@pytest.mark.parametrize("smiles", ["[OH-]", "[OH]", "[C-]#[O+]", "[13CH3]O", "F[C@](Cl)(Br)I",
                                    "F/C=C/F", "F/C=C\\F", "c1ncc[nH]1", "c1ccc2ccccc2c1",
                                    *("C1"+"C"*(n-1)+"1" for n in range(3, 9))])
def test_chemical_identity_survives_actual_mol_to_3d(smiles, tmp_path):
    drawing, summary = checked_payload(request(smiles), {})
    original = Chem.MolFromSmiles(smiles)
    assert chemical_identity(graph_from_drawing(drawing)) == chemical_identity(original)
    output = save_drawing(drawing, tmp_path, seed=20261214)
    graph = Chem.MolFromMolFile(output["path"], removeHs=False)
    assert chemical_identity(graph) == chemical_identity(original)
    assert Chem.GetFormalCharge(graph) == summary["charge"]
    assert sum(a.GetNumRadicalElectrons() for a in graph.GetAtoms()) == summary["radicals"]
    assert len(Chem.GetMolFrags(graph)) == 1
    assert summary["spin_multiplicity"] is None
    assert np.isfinite(graph.GetConformer().GetPositions()).all()


def test_maps_preserve_anchors_only_with_proven_atom_correspondence():
    drawing = drawing_from_source("NCCO")
    drawing.update(anchors=[0, 3], spin_multiplicity=1)
    initial = initial_payload(drawing)
    graph = Chem.MolFromMolBlock(initial["molblock"], removeHs=False)
    graph = Chem.RenumberAtoms(graph, [3, 2, 1, 0])
    new, info = from_ketcher(Chem.MolToMolBlock(graph, forceV3000=True), spin="1", previous=initial["previous"])
    assert new["anchors"] == [3, 0] and info["spin_multiplicity"] == 1
    graph.GetAtomWithIdx(0).SetAtomMapNum(0)
    new, info = from_ketcher(Chem.MolToMolBlock(graph), previous=initial["previous"])
    assert not new["anchors"] and info["spin_multiplicity"] is None
    assert initial["previous"]["anchors"] == drawing["anchors"]
    assert drawing["atoms"][0]["map"] == 1


@pytest.mark.parametrize("smiles", ["CC.O", "*CC", "C~N"])
def test_unsupported_chemistry_fails_without_guessing(smiles):
    with pytest.raises(ValueError):
        checked_payload(request(smiles), {})


def test_reaction_annotation_and_bad_multiplicity_are_not_silently_imported():
    data = request()
    for document in (
        {"root": {"nodes": []}},
        {"root": {"nodes": [{"type": "text", "text": "CO"}]}},
        {"root": {"nodes": [{"$ref": "mol0"}], "connections": [1]}, "mol0": {"type": "molecule"}},
    ):
        with pytest.raises(ValueError):
            checked_payload({**data, "ket": json.dumps(document)}, {})
    with pytest.raises(ValueError):
        checked_payload({**request("[OH]"), "spin": "1"}, {})
    with pytest.raises(ValueError):
        checked_payload({**data, "spin": "1.5"}, {})
    with pytest.raises(ValueError):
        from_ketcher(None)


def http(session, path, data=None, **headers):
    client = HTTPConnection("127.0.0.1", session.server.server_port, timeout=3)
    if data is not None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Editor-Session": session.token,
                   "Origin": session.origin, **headers}
        client.request("POST", "/" + session.token + "/" + path, body=payload, headers=headers)
    else:
        client.request("GET", "/" + session.token + "/" + path, headers=headers)
    response = client.getresponse()
    status, body = response.status, response.read()
    client.close()
    return status, body


def test_bridge_validates_each_return_preserves_draft_and_has_no_external_origin(tmp_path):
    session = KetcherSession(tmp_path, {"atoms": [], "bonds": [], "anchors": []}, tmp_path / "drafts")
    try:
        status, page = http(session, "")
        assert status == 200 and b"editor.js" in page
        assert http(session, "api/initial")[0] == 200
        assert http(session, "api/review", request(), Origin="https://example.org")[0] == 403
        assert http(session, "api/review", request(), **{"X-Editor-Session": "wrong"})[0] == 403
        assert http(session, "../metadata.json")[0] == 404
        status, body = http(session, "api/review", request())
        assert status == 200, body
        reviewed = json.loads(body)
        assert reviewed["formula"] == "C6H6"
        assert session.events.get(timeout=1)["type"] == "review"
        assert session.draft.is_file()
        assert http(session, "api/draft", {"ket": "[]", "molblock": ""})[0] == 422
        assert session.events.get(timeout=1)["type"] == "error"
        assert http(session, "api/review", {**request(), "ket": ket(2)})[0] == 422
        assert session.events.get(timeout=1)["type"] == "error"
        assert session.draft.is_file()
        assert http(session, "api/return", {**request("C1CCCCC1"), "proof": reviewed["proof"]})[0] == 422
        assert session.events.get(timeout=1)["type"] == "error"
        assert http(session, "api/return", {**request(), "proof": reviewed["proof"]})[0] == 200
        packet = session.events.get(timeout=1)
        assert packet["type"] == "return" and len(packet["drawing"]["atoms"]) == 6
        assert http(session, "api/dirty", {})[0] == 200
        assert session.events.get(timeout=1)["type"] == "dirty"
        # One Ketcher instance continues editing after using a structure.
        assert http(session, "api/review", request("c1ccc2ccccc2c1"))[0] == 200
        assert session.events.get(timeout=1)["info"]["formula"] == "C10H8"
    finally:
        session.close()


def test_verified_local_runtime_is_read_only_and_tampering_is_detected(tmp_path):
    target = tmp_path / "installed"
    target.mkdir()
    contents = {"index.html": b"<html></html>", "LICENSE": b"Apache-2.0", "NOTICE": b"EPAM"}
    for name, data in contents.items():
        (target / name).write_bytes(data)
    receipt = {"archive_sha256": runtime.ARCHIVE_SHA256,
               "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
    (target / "ae-package.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert runtime.ensure_runtime(target) == target
    (target / "index.html").write_text("changed", encoding="utf-8")
    assert not runtime.verified(target)
    with pytest.raises(ValueError, match="资源缺失或校验不符"):
        runtime.ensure_runtime(target)
    assert (target / "index.html").read_text(encoding="utf-8") == "changed"


def test_sync_rejects_older_edit_and_previous_molecule_before_changing_draft(tmp_path):
    session = KetcherSession(tmp_path, {"atoms": [], "bonds": [], "anchors": []}, tmp_path / "drafts")
    try:
        session.source_epoch = 7
        assert http(session, "api/dirty", {"revision": 3, "source_epoch": 7})[0] == 200
        assert http(session, "api/review", {**request(), "revision": 2, "source_epoch": 7})[0] == 409
        assert not session.draft.exists()
        assert http(session, "api/review", {**request(), "revision": 4, "source_epoch": 6})[0] == 409
        assert not session.draft.exists()
        assert http(session, "api/review", {**request(), "revision": 4, "source_epoch": 7,
                                             "automatic": True})[0] == 200
        assert session.events.get(timeout=1)["type"] == "dirty"
        packet = session.events.get(timeout=1)
        assert packet["automatic"] and packet["revision"] == 4 and packet["source_epoch"] == 7
        assert packet["info"]["formula"] == "C6H6"
    finally:
        session.close()


def test_replacing_the_source_keeps_an_independent_recoverable_ket_checkpoint(tmp_path):
    session = KetcherSession(tmp_path, {"atoms": [], "bonds": [], "anchors": []}, tmp_path / "drafts")
    try:
        first = ket()
        assert http(session, "api/draft", {"ket": first, "checkpoint": True})[0] == 200
        checkpoint, = session.directory.glob("drawing-checkpoint-*.ket")
        assert json.loads(checkpoint.read_text(encoding="utf-8")) == json.loads(first)
        assert http(session, "api/draft", {"ket": ket(2)})[0] == 200
        assert json.loads(session.draft.read_text(encoding="utf-8")) != json.loads(first)
        assert json.loads(checkpoint.read_text(encoding="utf-8")) == json.loads(first)
    finally:
        session.close()


def test_first_launch_uses_shipped_assets_with_no_network_or_user_cache(tmp_path, monkeypatch):
    import socket
    from urllib import request
    from adsorption_support import task_store
    from adsorption_support.ketcher_localization import BUNDLE, bilingual_bundle

    def forbidden(*_args, **_kwargs):
        pytest.fail("Bundled drawing assets attempted a network request")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(request, "urlopen", forbidden)
    monkeypatch.setattr(task_store, "default_store_path", lambda: tmp_path / "fresh" / "tasks.json")
    target = runtime.ensure_runtime()
    assert target == runtime.BUNDLED_RUNTIME
    assert "aeKetcherLanguage" in bilingual_bundle((target / BUNDLE).read_bytes()).decode()
    assert not (tmp_path / "fresh").exists()
    with pytest.raises(ValueError, match="重新安装完整程序"):
        runtime.ensure_runtime(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_official_chinese_resources_and_language_choice_survive_sessions(tmp_path):
    from adsorption_support.ketcher_localization import official_resources, save_language, stored_language
    resource = official_resources()
    assert set(resource) == {"common", "toolbar", "toolbars", "dialogs", "components", "settings"}
    assert resource["toolbar"]["menu"]["settings"] == "设置"
    assert resource["toolbar"]["tools"]["flipHorizontal"] == "水平翻转"
    directory = tmp_path / "molecules"
    assert stored_language(directory) == "zh-CN"
    save_language(directory, "en")
    assert stored_language(directory) == "en"
    with pytest.raises(ValueError):
        save_language(directory, "unknown")
    assert stored_language(directory) == "en"
    session = KetcherSession(tmp_path, {"atoms": [], "bonds": [], "anchors": []}, directory)
    try:
        assert json.loads(http(session, "api/initial")[1])["language"] == "en"
        assert http(session, "api/language", {"language": "zh-CN"})[0] == 200
        assert session.events.get(timeout=1) == {"type": "language", "language": "zh-CN"}
        assert stored_language(directory) == "zh-CN"
    finally:
        session.close()


def test_language_adapter_refuses_another_bundle():
    from adsorption_support.ketcher_localization import bilingual_bundle
    with pytest.raises(ValueError, match="版本不符"):
        bilingual_bundle(b"unverified script")
