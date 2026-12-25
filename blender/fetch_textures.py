"""Download the CC0 material scans from Poly Haven into tex/."""
import concurrent.futures as cf, json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = "red_oak_veneer oak_veneer_01 cherry_veneer walnut_veneer white_maple_veneer brown_leather fabric_leather_02 rough_linen poly_wool_herringbone cotton_jersey".split()
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "apartment-model/1.0"}), timeout=60).read()


def one(i):
    files = json.loads(get("https://api.polyhaven.com/files/" + i))
    for key, name in (("Diffuse", "diff"), ("Rough", "rough"), ("nor_gl", "nor")):
        with open(f"{HERE}/tex/{i}_{name}.jpg", "wb") as f: f.write(get(files[key]["2k"]["jpg"]["url"]))
    return i


os.makedirs(HERE + "/tex", exist_ok=True)
with cf.ThreadPoolExecutor(8) as pool:
    for i in pool.map(one, IDS): print(i)
