"""Local interface SOAP selection; exact equivalence remains coordinate based."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
import hashlib
import heapq
import json
import tempfile

from ase import Atoms
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .contact_quality import fields as contact_quality


DESCRIPTOR_VERSION = "interface-soap-1.1"


class FeatureStore:
    """Disk-backed, exact float64 features with a bounded read cache."""

    def __init__(self, directory, cache_bytes=256 * 2**20):
        self.handle = tempfile.TemporaryFile(dir=directory, buffering=0)
        self.cache_limit = max(0, int(cache_bytes))
        self.records, self.cache = [], OrderedDict()
        self.cache_bytes = 0
        self.data_bytes = 0

    def append(self, feature):
        vectors = np.asarray(feature["vectors"], dtype=np.float64)
        offset = self.handle.seek(0, 2)
        vectors.tofile(self.handle)
        self.records.append((offset, vectors.shape, feature["labels"]))
        self.data_bytes += vectors.nbytes

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        offset, shape, labels = self.records[index]
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        self.handle.seek(offset)
        vectors = np.fromfile(self.handle, dtype=np.float64, count=int(np.prod(shape))).reshape(shape)
        feature = {"vectors": vectors, "labels": labels}
        while self.cache and self.cache_bytes + vectors.nbytes > self.cache_limit:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= old["vectors"].nbytes
        if vectors.nbytes <= self.cache_limit:
            self.cache[index] = feature
            self.cache_bytes += vectors.nbytes
        return feature

    def clear_cache(self):
        self.cache.clear()
        self.cache_bytes = 0

    def close(self):
        self.clear_cache()
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def contact_class(record):
    """Coarse decision stratum, without noisy distance or arbitrary atom ids."""
    contacts = record.get("expected_contacts", [])
    elements = sorted(Counter(str(a.get("element", "unknown")) for a in record.get("surface_atoms", [])).items())
    return json.dumps([contact_quality(record)["contact_status"], record.get("surface_side", "top"), record.get("binding_mode", "unknown"),
                       record.get("budget_group", "unrecorded"), elements,
                       sorted(Counter(edge.get("contact_class", "chemical") for edge in contacts).items())],
                      sort_keys=True)


def interface_features(slab, molecule_symbols, candidates, *, r_cut=5., n_max=6, l_max=4, sigma=.5,
                       cancel_event=None, feature_store=None):
    """SOAP at a fixed set of all adsorbate atoms, including their neighbours.

    Every centre sees the actual substrate inside r_cut. Placement hypotheses
    never choose or change descriptor centres. Species matching is a soft
    environment comparison, not a molecular-graph or strict-equivalence test.
    """
    try:
        from dscribe.descriptors import SOAP
    except ImportError as error:
        raise ValueError("联合后端需要 DScribe：请离线安装 requirements-backend.txt。") from error
    substrate = [site.specie.symbol for site in slab]
    symbols = substrate + list(molecule_symbols)
    elements = sorted(set(symbols))
    soap = SOAP(species=elements, periodic=True, average="off", sparse=False,
                r_cut=r_cut, n_max=n_max, l_max=l_max, sigma=sigma)
    from .runtime_budget import current_budget
    budget = current_budget()
    features = feature_store if feature_store is not None else []
    for candidate in candidates:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("SOAP 结构描述已取消。")
        if budget is not None:
            budget.wait_for_room()
        substrate_coords = candidate.get("slab_coords", slab.cart_coords)
        positions = np.vstack((substrate_coords, candidate["coords"]))
        if positions.shape != (len(symbols), 3) or not np.isfinite(positions).all():
            raise ValueError("SOAP 输入必须保持原子身份与有限坐标。")
        # Slab images in a/b only. A too-small vacuum must never inject an
        # artificial neighbouring slab into an interface descriptor.
        from .geometry import boundary_conditions
        atoms = Atoms(symbols, positions=positions, cell=slab.lattice.matrix,
                      pbc=boundary_conditions(slab)["geometry_search_pbc"])
        centers = list(range(len(slab), len(symbols)))
        vectors = np.asarray(soap.create(atoms, centers=centers), dtype=float)
        if not np.isfinite(vectors).all():
            raise ValueError("SOAP 返回非有限描述符。")
        lengths = np.linalg.norm(vectors, axis=1)
        vectors /= np.maximum(lengths[:, None], 1e-15)
        labels = [("adsorbate", symbol) for symbol in molecule_symbols]
        features.append({"vectors": vectors, "labels": labels})
    return features, {"version": DESCRIPTOR_VERSION, "implementation": "DScribe.SOAP",
                      "r_cut": r_cut, "n_max": n_max, "l_max": l_max, "sigma": sigma,
                      "species": elements, "periodic_axes": list(boundary_conditions(slab)["geometry_search_pbc"]),
                      "centers": "all_adsorbate_atoms;actual_substrate_neighbours;independent_of_contact_labels",
                      "comparison": "species_and_role_constrained_assignment",
                      "strict_equivalence": False}


def soap_distance(first, second):
    labels = sorted(set(first["labels"]) | set(second["labels"]))
    total, count = 0., 0
    for label in labels:
        left = np.array([i for i, value in enumerate(first["labels"]) if value == label], dtype=int)
        right = np.array([i for i, value in enumerate(second["labels"]) if value == label], dtype=int)
        if len(left) != len(right):
            raise ValueError("SOAP 比较需要相同的分子组成和中心角色；不以固定大距离代替不可比数据。")
        if not len(left):
            continue
        # Direct squared differences give exactly zero for identical vectors;
        # 2-2*dot suffers cancellation and can invent ~1e-8 self-distances.
        costs = cdist(first["vectors"][left], second["vectors"][right], metric="sqeuclidean")
        rows, cols = linear_sum_assignment(costs)
        total += float(costs[rows, cols].sum())
        count += len(rows)
    return float(np.sqrt(total / max(count, 1)))


def select_diverse(candidates, features, budget, *, priorities=None):
    """Cover contact strata, then greedy farthest point; never delete members."""
    if len(candidates) != len(features):
        raise ValueError("SOAP 描述符与候选数不一致。")
    if isinstance(budget, bool) or int(budget) != budget or budget < 1:
        raise ValueError("结构选样预算必须为正整数。")
    if not candidates:
        return {"indices": [], "uncovered_classes": [], "reasons": {}}
    classes = [contact_class(row) for row in candidates]
    priorities = list(priorities) if priorities is not None else [None] * len(candidates)
    if len(priorities) != len(candidates):
        raise ValueError("优先级数量与候选不一致。")
    def rank(i):
        from .contact_quality import search_priority
        energy = priorities[i]
        return (search_priority(candidates[i]), energy is None or not np.isfinite(energy),
                float(energy) if energy is not None and np.isfinite(energy) else 0.,
                int(candidates[i].get("candidate_id", i)))
    groups = defaultdict(list)
    for i, key in enumerate(classes):
        groups[key].append(i)
    representatives = [min(indices, key=rank) for indices in groups.values()]
    representatives.sort(key=rank)
    selected = representatives[:int(budget)]
    reasons = {i: "lowest_available_priority_in_contact_class" for i in selected}
    minimum = np.full(len(candidates), np.inf)
    def update(index):
        for j in range(len(candidates)):
            minimum[j] = min(minimum[j], soap_distance(features[index], features[j]))
        minimum[selected] = -1
    for i in selected:
        update(i)
    while len(selected) < min(int(budget), len(candidates)):
        i = min((j for j in range(len(candidates)) if j not in reasons), key=lambda j: (-minimum[j], rank(j)))
        selected.append(i)
        reasons[i] = "SOAP_farthest_point_within_retained_candidates"
        update(i)
    covered = {classes[i] for i in selected}
    return {"indices": selected, "reasons": reasons,
            "uncovered_classes": sorted(set(classes) - covered),
            "member_policy": "all_candidates_retained; selection_is_not_strict_deduplication"}


def descriptor_shortlist(candidates, budget):
    """Bound expensive SOAP work by contact/conformer strata and spread order."""
    groups = defaultdict(list)
    for i, row in enumerate(candidates):
        groups[(contact_class(row), row.get("conformer_id"))].append(i)
    streams = deque()
    for key, indices in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        # Breadth-first interval bisection covers the beginning, middle and
        # end of deterministic pose streams before neighbouring orientations.
        queue, spread = deque([(0, len(indices))]), []
        while queue:
            start, stop = queue.popleft()
            if start >= stop:
                continue
            middle = (start + stop) // 2
            spread.append(indices[middle])
            queue.extend(((start, middle), (middle + 1, stop)))
        streams.append(deque(spread))
    chosen = []
    while streams and len(chosen) < budget:
        stream = streams.popleft()
        chosen.append(stream.popleft())
        if stream:
            streams.append(stream)
    covered = {(contact_class(candidates[i]), candidates[i].get("conformer_id")) for i in chosen}
    return chosen, {"method": "contact_conformer_round_robin_and_interval_spread",
                    "source_count": len(candidates), "descriptor_count": len(chosen),
                    "uncovered_strata": [repr(key) for key in groups if key not in covered],
                    "candidate_files_deleted": False}


def shortlist_ledger(path, budget, *, seed=61453, cancel_event=None):
    """Two streaming passes; at most budget full coordinate records in RAM."""
    counts, total, maximum_id = Counter(), 0, 0
    def accepted():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("候选台账读取已取消。")
                row = json.loads(line)
                if row.get("file") and row.get("reason") is None:
                    yield row
    def group(row):
        key = json.dumps([contact_class(row), row.get("conformer_id")], sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()
    for row in accepted():
        counts[group(row)] += 1
        total += 1
        maximum_id = max(maximum_id, int(row["candidate_id"]))
    capacities = dict.fromkeys(counts, 0)
    queue = deque(sorted(counts))
    for _ in range(min(int(budget), total)):
        key = queue.popleft()
        capacities[key] += 1
        if capacities[key] < counts[key]:
            queue.append(key)
    heaps = defaultdict(list)
    for row in accepted():
        key = group(row)
        if not capacities[key]:
            continue
        priority = int.from_bytes(hashlib.sha256(f"{seed}:{row['candidate_id']}".encode()).digest(), "big")
        entry = (-priority, int(row["candidate_id"]), row)
        heap = heaps[key]
        if len(heap) < capacities[key]:
            heapq.heappush(heap, entry)
        elif entry[:2] > heap[0][:2]:
            heapq.heapreplace(heap, entry)
    rows = sorted((item[2] for heap in heaps.values() for item in heap), key=lambda row: row["candidate_id"])
    return rows, {"method": "streaming_contact_conformer_strata_seeded_reservoir",
                  "source_count": total, "descriptor_count": len(rows), "maximum_candidate_id": maximum_id,
                  "stratum_count": len(counts), "uncovered_stratum_count": sum(not n for n in capacities.values()),
                  "coordinate_record_memory_bound": int(budget), "seed": int(seed), "candidate_files_deleted": False}
