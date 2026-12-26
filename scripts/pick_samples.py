"""List candidate COCO val2017 images under CC BY 2.0 (licence id 4) with street-scene objects.

Usage: python3 scripts/pick_samples.py .cache/instances_val2017.json
Prints candidates; the chosen ids are fixed in scripts/fetch_samples.py.
"""
import json, sys, collections

d = json.load(open(sys.argv[1]))
lic = {l['id']: l for l in d['licenses']}
cats = {c['id']: c['name'] for c in d['categories']}
anns = collections.defaultdict(list)
for a in d['annotations']:
    anns[a['image_id']].append(a)
want = {'person', 'car', 'bus', 'truck', 'bicycle', 'motorcycle', 'traffic light', 'stop sign', 'dog'}
rows = []
for im in d['images']:
    if im['license'] != 4 or im['width'] < 600:
        continue
    a = [x for x in anns[im['id']] if not x['iscrowd'] and x['area'] > 900]
    if any(x['iscrowd'] for x in anns[im['id']]):
        continue
    names = [cats[x['category_id']] for x in a]
    s = set(names)
    if len(a) < 3 or len(a) > 14 or not (s & {'car', 'bus', 'truck', 'bicycle', 'motorcycle'}) or 'person' not in s:
        continue
    if not s <= want:
        continue
    rows.append((len(s), im['id'], im['file_name'], im['width'], im['height'], collections.Counter(names).most_common(), im['flickr_url']))
rows.sort(reverse=True)
print(lic[4])
for r in rows[:60]:
    print(r)
