"""Fetch the sample images (Open Images V4, all CC BY 2.0 Flickr photos) and write their
ground-truth boxes and credits to src/data/samples.json.

Open Images records the photographer (Author), the Flickr page and the licence of every
image, and its human-drawn boxes are CC BY 4.0 (Google). COCO records no photographer
name, so COCO photos are not used. Open Images labels are mapped to the detector's
COCO class names; group-of and depiction boxes are dropped.

Usage (from the repo root; the CSVs are large, keep them in .cache/oi):
  base=https://storage.googleapis.com/openimages
  for f in 2018_04/train/train-images-boxable-with-rotation.csv 2018_04/train/train-annotations-bbox.csv \
           2018_04/validation/validation-images-with-rotation.csv v5/validation-annotations-bbox.csv \
           2018_04/test/test-images-with-rotation.csv v5/test-annotations-bbox.csv \
           v7/oidv7-class-descriptions-boxable.csv; do curl -sO --output-dir .cache/oi $base/$f; done
  python3 scripts/fetch_samples.py .cache/oi

Images are the Flickr 640-px thumbnail Open Images lists, or, where Flickr no longer serves
it, the Open Images mirror copy resized to 640 px on the long side.
"""
import csv, html, io, json, os, subprocess, sys

from PIL import Image

# (Open Images id, scene, title, alt). The first one is the default sample.
CHOSEN = [
    ('6506a82c7ae63fde', 'road', 'Signal junction', 'Waiting at a junction with traffic lights, a pickup ahead and a roadworks sign.'),
    ('b2e0d37fac6ecbc4', 'road', 'City crossing', 'Cars and pedestrians at a zebra crossing in a city centre.'),
    ('21e56947aa6c2595', 'road', 'Motorway from the car', 'A view from the driver\'s seat on an interstate: a dump truck and cars under overhead exit signs.'),
    ('33f7c1d7e4d0aea4', 'road', 'Mixed traffic', 'A cyclist, a motorbike, a bus and cars sharing a city street with a bike lane.'),
    ('00010bf498b64bab', 'road', 'Rainy night', 'A wet street at night with a minibus, cars, neon signs and traffic lights.'),
    ('0061ec6e9576b520', 'road', 'Wet crossing', 'A rain-soaked crossing with an SUV, parked cars and a pedestrian.'),
    ('18602f2c57536823', 'road', 'Fog', 'Trucks and cars on a road in thick fog.'),
    ('fa37ea9d12a22493', 'road', 'Motorway from the roadside', 'A curving motorway seen from a bridge, cars and vans under a gantry sign.'),
    ('0a42a536fb382157', 'road', 'Roundabout from above', 'A roundabout seen from a high camera, with small cars and a bus.'),
    ('033bf776569d6538', 'road', 'Flooded car park', 'Pickups and cars in a flooded supermarket car park.'),
]

MAP = {'Car': 'car', 'Taxi': 'car', 'Van': 'car', 'Truck': 'truck', 'Bus': 'bus',
       'Person': 'person', 'Man': 'person', 'Woman': 'person', 'Boy': 'person', 'Girl': 'person',
       'Bicycle': 'bicycle', 'Motorcycle': 'motorcycle', 'Traffic light': 'traffic light', 'Stop sign': 'stop sign'}
LICENCES = {'https://creativecommons.org/licenses/by/2.0/': 'CC BY 2.0'}

root = sys.argv[1]
names = {r[0]: r[1] for r in csv.reader(open(os.path.join(root, 'oidv7-class-descriptions-boxable.csv')))}
want = {c[0] for c in CHOSEN}
meta, boxes = {}, {i: [] for i in want}
for f in ['train-images-boxable-with-rotation.csv', 'validation-images-with-rotation.csv', 'test-images-with-rotation.csv']:
    for r in csv.DictReader(open(os.path.join(root, f), encoding='utf-8')):
        if r['ImageID'] in want:
            meta[r['ImageID']] = r
for f in ['train-annotations-bbox.csv', 'validation-annotations-bbox.csv', 'test-annotations-bbox.csv']:
    with open(os.path.join(root, f)) as fh:
        for line in fh:
            if line[:16] in want:
                r = next(csv.reader([line]))
                boxes[r[0]].append(r)
assert set(meta) == want, want - set(meta)


def curl(url, check=True):
    return subprocess.run(['curl', '-sfL', '-m', '120', url], check=check, capture_output=True).stdout


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax1, bx1) - max(a[0], b[0])), max(0, min(ay1, by1) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih)


os.makedirs('public/samples', exist_ok=True)
for f in os.listdir('public/samples'):
    if f.endswith('.jpg') and f[:-4] not in want:
        os.remove(os.path.join('public/samples', f))
out = []
for iid, scene, title, alt in CHOSEN:
    m = meta[iid]
    assert m['Rotation'] in ('', '0', '0.0'), iid
    lic = LICENCES[m['License']]
    fn = f'public/samples/{iid}.jpg'
    if not os.path.exists(fn):
        data = curl(m['Thumbnail300KURL'], check=False) if m['Thumbnail300KURL'] else b''
        if data[:2] == b'\xff\xd8':
            open(fn, 'wb').write(data)
        else:  # gone from Flickr: the Open Images copy, resized like the thumbnails
            im = Image.open(io.BytesIO(curl(f"https://s3.amazonaws.com/open-images-dataset/{m['Subset']}/{iid}.jpg"))).convert('RGB')
            im.thumbnail((640, 640), Image.LANCZOS)
            im.save(fn, quality=90)
    W, H = Image.open(fn).size
    gt = []
    for r in boxes[iid]:
        # ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside
        cls = MAP.get(names[r[2]])
        if not cls or r[10] == '1' or r[11] == '1':
            continue
        x0, x1, y0, y1 = (float(v) for v in r[4:8])
        b = [round(x0 * W, 1), round(y0 * H, 1), round((x1 - x0) * W, 1), round((y1 - y0) * H, 1)]
        if any(g['cls'] == cls and iou(g['box'], b) > 0.8 for g in gt):
            continue  # same object under two labels (e.g. Person and Man)
        gt.append({'cls': cls, 'box': b})
    out.append({
        'id': iid, 'scene': scene, 'title': title, 'alt': alt, 'file': f'samples/{iid}.jpg', 'width': W, 'height': H, 'gt': gt,
        'credit': {
            'author': html.unescape(m['Author']),
            'authorUrl': m['AuthorProfileURL'],
            'photoTitle': html.unescape(m['Title']),
            'sourceUrl': m['OriginalLandingURL'],
            'licence': lic,
            'licenceUrl': m['License'],
            'dataset': f"Open Images V4 {m['Subset']} {iid}",
        },
    })
    print(iid, scene, W, H, len(gt), sorted({g['cls'] for g in gt}), os.path.getsize(fn), m['Author'])
os.makedirs('src/data', exist_ok=True)
json.dump(out, open('src/data/samples.json', 'w'), indent=1, ensure_ascii=False)
print(len(out), 'samples,', sum(len(s['gt']) for s in out), 'boxes')
