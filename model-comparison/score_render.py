"""Score a method's pictures of the hidden photos.  score_render.py NAME FOLDER MINUTES [cameras-folder]
FOLDER holds either gsplat's side-by-side renders (val_*.png) or one picture per photo, named like the photo."""
import re, shutil, sys
import torch
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from common import *

name, folder, minutes = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
extra = dict(a.split("=", 1) for a in sys.argv[4:])
test = names()[::8]
SHOW = [test[i] for i in (1, 2, 30, 42, 56, 64, 75, 91, 116, 121)]
side = sorted(p for p in folder.rglob("val_*.png") if re.fullmatch(r"val_(step\d+_)?\d{4}\.png", p.name))
if side:
    steps = [int(m.group(1)) for p in side if (m := re.search(r"step(\d+)", p.name))]
    if steps:
        side = [p for p in side if f"step{max(steps)}_" in p.name]
    placed = set(p.name for p in (Path(extra["data"]) / "images").iterdir()) if "data" in extra else set(names())
    order = [n for n in test if n in placed]
    assert len(order) == len(side), (len(order), len(side))
    pic = dict(zip(order, side))
else:
    found = {p.stem: p for p in folder.rglob("*") if p.suffix.lower() in (".png", ".jpg") and "depth" not in str(p)}
    pic = {n: found[n[:-4]] for n in test if n[:-4] in found}
psnr, ssim = PeakSignalNoiseRatio(data_range=1.0).cuda(), StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()
out = ROOT / "docs/img" / name
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
S = []
for n, p in pic.items():
    gt = Image.open(image_path(n)).convert("RGB")
    im = Image.open(p).convert("RGB")
    if side:
        im = im.crop((im.width // 2, 0, im.width, im.height))
    if im.size != gt.size:
        im = im.resize(gt.size, Image.LANCZOS)
    a, b = (torch.from_numpy(np.asarray(x).copy()).permute(2, 0, 1)[None].cuda().float() / 255 for x in (im, gt))
    with torch.no_grad():
        S.append([psnr(a, b).item(), ssim(a, b).item(), lpips(a, b).item()])
    psnr.reset(); ssim.reset(); lpips.reset()
    if n in SHOW:
        im.resize((1114, 634), Image.LANCZOS).save(out / f"{SHOW.index(n)}.jpg", quality=86)
        g = ROOT / "docs/img/photo"
        g.mkdir(exist_ok=True)
        gt.resize((1114, 634), Image.LANCZOS).save(g / f"{SHOW.index(n)}.jpg", quality=86)
m = np.mean(S, 0)
extra.pop("data", None)
record("pictures", name, psnr=round(m[0], 2), ssim=round(m[1], 4), lpips=round(m[2], 3), photos=len(S), minutes=round(minutes, 1), **extra)
print("OK", name, m, len(S))
