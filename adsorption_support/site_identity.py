"""One physical-site identity convention across proposal backends."""
import numpy as np

VERSION = "periodic-site-identity-2"


def topology_key(site):
    """Remove one common lattice shift, preserving relative endpoint images."""
    atoms = sorted((int(a["index"]), tuple(int(x) for x in a["image"]))
                   for a in site["surface_atoms"])
    if not atoms:
        raise ValueError("位点必须具有真实的基底端点。")
    reference = np.asarray(atoms[0][1])
    return (site["side"], site["site_type"], tuple(
        (i, tuple((np.asarray(image) - reference).tolist())) for i, image in atoms))


def physical_site_key(site):
    return (*topology_key(site), tuple(np.round(site["coordinate"], 6)))
