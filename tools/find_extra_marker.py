#!/usr/bin/env python3
"""Where is the 'extra' marker? usage: find_extra_marker.py frames.csv gt_x [gt_y] [radius=0.5]
Prints positions (rounded to 10 cm) of every marker NOT matching the GT object, with how many
frames each appears in. A spot present in ~100% of frames = static scene object (cone, tripod...)."""
import sys, csv, collections
f, gx = sys.argv[1], float(sys.argv[2])
gy = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
r = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
cnt, n = collections.Counter(), 0
for row in csv.DictReader(open(f)):
    n += 1
    for i in range(3):
        try: x, y, z = (float(row[f'marker{i}_{a}']) for a in 'xyz')
        except (KeyError, ValueError): continue
        if ((x-gx)**2 + (y-gy)**2) ** 0.5 > r:
            cnt[(round(x, 1), round(y, 1), round(z, 1))] += 1
print(f'{n} frames')
for k, v in cnt.most_common(8): print(f'  x={k[0]:6.1f} y={k[1]:5.1f} z={k[2]:4.1f}   {v}/{n} frames ({100*v/n:.0f}%)')
