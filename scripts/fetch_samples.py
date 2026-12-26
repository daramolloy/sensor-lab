"""Fetch the chosen COCO val2017 sample images (all CC BY 2.0, COCO licence id 4)
and write their ground-truth boxes and credits to src/data/samples.json.

Usage (from the repo root):
  curl -L -o .cache/ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -j .cache/ann.zip annotations/instances_val2017.json -d .cache
  python3 scripts/fetch_samples.py .cache/instances_val2017.json
"""
import json, os, sys, urllib.request, collections

CHOSEN = [
    (206487, 'Trolleybus and traffic', 'A bus, a motorbike and cars in a city street.'),
    (274272, 'Bus at the bridge', 'A bus and cars at a gantry with speed signs.'),
    (538364, 'Night junction', 'A police motorbike at a lit junction after dark.'),
    (393226, 'Crossing', 'A pedestrian crossing in front of an ice-cream van.'),
    (138979, 'Bus stop', 'A city bus, an SUV and people at a stop.'),
    (392722, 'Village green', 'A double-decker bus by a lane of houses.'),
    (314251, 'Scooters', 'Scooters on a tree-lined avenue.'),
    (278705, 'Skaters', 'Skateboarders crossing a street of parked cars.'),
]

d = json.load(open(sys.argv[1]))
lic = {l['id']: l for l in d['licenses']}
cats = {c['id']: c['name'] for c in d['categories']}
ims = {im['id']: im for im in d['images']}
anns = collections.defaultdict(list)
for a in d['annotations']:
    anns[a['image_id']].append(a)

os.makedirs('public/samples', exist_ok=True)
out = []
for iid, title, alt in CHOSEN:
    im = ims[iid]
    assert im['license'] == 4, iid
    fn = f'public/samples/{iid:012d}.jpg'
    if not os.path.exists(fn):
        urllib.request.urlretrieve(im['coco_url'], fn)
    photo_id = os.path.basename(im['flickr_url']).split('_')[0]
    boxes = [
        {'cls': cats[a['category_id']], 'box': [round(v, 1) for v in a['bbox']]}
        for a in anns[iid] if not a['iscrowd']
    ]
    out.append({
        'id': f'{iid:012d}',
        'title': title,
        'alt': alt,
        'file': f'samples/{iid:012d}.jpg',
        'width': im['width'],
        'height': im['height'],
        'gt': boxes,
        'credit': {
            'source': 'COCO 2017 val (Lin et al. 2014), originally from Flickr',
            'cocoUrl': im['coco_url'],
            'flickrPhotoId': photo_id,
            'flickrUrl': f'https://www.flickr.com/photo.gne?id={photo_id}',
            'licence': 'CC BY 2.0',
            'licenceUrl': lic[4]['url'].replace('http://', 'https://'),
            'dateCaptured': im['date_captured'],
        },
    })
os.makedirs('src/data', exist_ok=True)
json.dump(out, open('src/data/samples.json', 'w'), indent=1)
print(len(out), 'samples,', sum(len(s['gt']) for s in out), 'boxes')
