"""COLMAP with learned features (ALIKED + LightGlue) in place of SIFT. Reuses features and matches that are already on disk."""
import shutil
from hloc import extract_features, match_features, pairs_from_retrieval
from hloc.reconstruction import get_image_ids
from hloc.triangulation import import_features, import_matches
import pycolmap
from common import *
o = ROOT / "runs/aliked"; o.mkdir(parents=True, exist_ok=True)
for d in ("sfm", "best"): shutil.rmtree(o / d, ignore_errors=True)
im = DATA / "images"
r = extract_features.main(extract_features.confs["eigenplaces"], im, o)
if not (o / "pairs.txt").exists():
    pairs_from_retrieval.main(r, o / "p.txt", num_matched=50)
    P = {tuple(sorted(l.split())) for l in (o / "p.txt").read_text().splitlines()}
    N = names()
    P |= {tuple(sorted((N[i], N[j]))) for i in range(len(N)) for j in range(i + 1, min(i + 13, len(N)))}
    (o / "pairs.txt").write_text("\n".join(f"{a} {b}" for a, b in sorted(P)))
f = extract_features.main(extract_features.confs["aliked-n16"], im, o)
m = match_features.main(match_features.confs["aliked+lightglue"], o / "pairs.txt", extract_features.confs["aliked-n16"]["output"], o)
# hloc's own reconstruction step was written for an older pycolmap, so the same steps are called directly here
(o / "sfm/models").mkdir(parents=True); db = o / "sfm/database.db"
ro = pycolmap.ImageReaderOptions(); ro.camera_model = "PINHOLE"
_d = pycolmap.Database.open(str(db)) if hasattr(pycolmap.Database, "open") else pycolmap.Database(str(db)); _d.close()   # makes the empty database
pycolmap.import_images(str(db), str(im), pycolmap.CameraMode.SINGLE, options=ro)
ids = get_image_ids(db); print("photos in database", len(ids), flush=True)
import_features(ids, db, f); import_matches(ids, db, o / "pairs.txt", m, None, False)
vo = pycolmap.TwoViewGeometryOptions(); vo.ransac.max_num_trials = 20000; vo.ransac.min_inlier_ratio = .1
pycolmap.verify_matches(str(db), str(o / "pairs.txt"), options=vo); print("matches checked", flush=True)
po = pycolmap.IncrementalPipelineOptions(); po.num_threads = 16
recs = pycolmap.incremental_mapping(str(db), str(im), str(o / "sfm/models"), options=po)
rec = max(recs.values(), key=lambda x: x.num_reg_images())
(o / "best/0").mkdir(parents=True); rec.write(str(o / "best/0")); print(len(recs), "pieces", rec.summary())
