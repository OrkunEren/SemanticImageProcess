import itertools
import cv2 as cv,numpy as np,sys,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent
root = p / 'DroneImageDataset'
rows = [dict(source_id=x.stem, image_path=x.relative_to(root))
        for x in sorted((root/'Dataset/training_set/images').rglob('*'))
        if x.suffix.lower() in {'.jpg', '.jpeg'}]
cv.setNumThreads(1)
def extract(r):
 im=cv.imread(str(p/'DroneImageDataset'/r['image_path']),cv.IMREAD_REDUCED_GRAYSCALE_8)
 k,d=cv.SIFT_create(nfeatures=350).detectAndCompute(im,None)
 return np.float32([x.pt for x in k]),d
with ThreadPoolExecutor(6) as pool: features=list(pool.map(extract,rows))
f=features
def match(i):
 a,d=f[i]
 bf=cv.BFMatcher()
 out=[]
 for j in range(i):
  b,e=f[j]
  m=[x for x,y in bf.knnMatch(d,e,k=2) if x.distance<0.75*y.distance]
  if len(m)<8:continue
  x=a[[v.queryIdx for v in m]]
  y=b[[v.trainIdx for v in m]]
  M,mask=cv.estimateAffinePartial2D(x,y,ransacReprojThreshold=4)
  if M is not None and 0.4 < np.linalg.norm(M[0,:2]) < 2.5 and len({v.trainIdx for v,ok in zip(m,mask.ravel()) if ok})>=8 and mask.sum()>=8 and cv.contourArea(cv.convexHull(x[mask.ravel()>0]))>2500:
   out.append((rows[i]['source_id'],rows[j]['source_id'],int(mask.sum())))
 return out

# A zero-weight self link records membership even for isolated images.
target = p / 'src/preprocessing/scene_links.csv'
tmp = target.with_suffix('.tmp')
with ThreadPoolExecutor(8) as pool, tmp.open('w', newline='') as file:
    writer = csv.writer(file)
    for group in pool.map(match, reversed(range(len(f)))):
        writer.writerows(group)
    for row in rows:
        writer.writerow((row['source_id'], row['source_id'], 0))
tmp.replace(target)
