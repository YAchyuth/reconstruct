import json
s=json.load(open('status.json'));print(' | '.join(f"{k}:{v['state']}{'('+str(v['minutes'])+')' if 'minutes' in v else ''}{' '+v['why'] if 'why' in v else ''}" for k,v in s.items()))
r=json.load(open('results.json'))
for k,v in r.get('cameras',{}).items(): print('CAM',k,*[f"{a}={v.get(a)}" for a in ('median_cm','p90_cm','median_deg','within_5cm_2deg','within_25cm_5deg','group_median_cm','photos_placed','focal_error_pct','minutes','pieces')])
for k,v in r['pictures'].items(): print('PIC',k,v['psnr'],v['ssim'],v['lpips'],v['minutes'],v.get('splats'))
