"""Fetch Esri World Imagery tiles covering the Figure 1 map frame and stitch them into one PNG (spatial/ is gitignored).
Run from the project root:  pixi run python scripts/prep_fetch_satellite.py
Output: spatial/satellite_kanyaboli.png and spatial/satellite_kanyaboli.json (lon/lat extent of the mosaic)
Imagery: Esri, Maxar, Earthstar Geographics and the GIS User Community (Esri World Imagery); credit it wherever the figure is used.
"""
import io, json, math, concurrent.futures as cf
import requests
from PIL import Image

Z = 17
LON0, LON1, LAT0, LAT1 = 34.140, 34.226, 0.044, 0.126          # slightly larger than the map frame
URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
def tile_xy(lon, lat, z):
    n = 2 ** z; x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y
def tile_lonlat(x, y, z):
    n = 2 ** z; lon = x / n * 360 - 180; lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))); return lon, lat
xa, ya = tile_xy(LON0, LAT1, Z); xb, yb = tile_xy(LON1, LAT0, Z)
xs = range(int(xa), int(xb) + 1); ys = range(int(ya), int(yb) + 1)
print(f"z{Z}: {len(xs)} x {len(ys)} = {len(xs) * len(ys)} tiles")
sess = requests.Session(); sess.headers["User-Agent"] = "anokin-figure-script (academic; sanjay.c.nagi@gmail.com)"
def get(xy):
    x, y = xy
    for _ in range(3):
        r = sess.get(URL.format(z=Z, x=x, y=y), timeout=30)
        if r.ok: return xy, Image.open(io.BytesIO(r.content)).convert("RGB")
    raise RuntimeError(f"tile {xy} failed: {r.status_code}")
mosaic = Image.new("RGB", (len(xs) * 256, len(ys) * 256))
with cf.ThreadPoolExecutor(6) as ex:
    for (x, y), im in ex.map(get, [(x, y) for x in xs for y in ys]):
        mosaic.paste(im, ((x - xs[0]) * 256, (y - ys[0]) * 256))
mosaic.save("spatial/satellite_kanyaboli.png")
w, n_ = tile_lonlat(xs[0], ys[0], Z); e, s = tile_lonlat(xs[-1] + 1, ys[-1] + 1, Z)
json.dump({"zoom": Z, "west": w, "east": e, "north": n_, "south": s, "source": "Esri World Imagery"}, open("spatial/satellite_kanyaboli.json", "w"))
print(mosaic.size, w, e, s, n_)
