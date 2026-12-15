"""Export checked native- and common-grid diagnostics. All means are equally weighted by turn."""
from pathlib import Path
import argparse
import csv
import numpy as np
from servo_grid import ROOT, NATIVE, UNIFIED, s, TAGS, tc, dyn, table
from verify_servo import rows, info

def collect():
    comparisons=[]
    joints=[]
    for root,arms,filename in [(NATIVE,s.ARMS,'逐次误差.csv'),(UNIFIED,TAGS,'相同时钟误差.csv')]:
        records=rows(root/filename)
        for key in arms:
            group=[row for row in records if row['arm']==key]
            tc.require([x['case'] for x in group]==tc.CASES,'missing or duplicate case')
            def avg(k):
                return float(np.mean([abs(float(x[k])) for x in group]))
            comparisons.append(dict(时钟=root.name,方案=key,试次=len(group),
                末角平均绝对差_deg=avg('end_error'),最差末角绝对差_deg=max(abs(float(x['end_error'])) for x in group),
                偏航RMSE_deg=avg('yaw_rmse'),中段角速度平均绝对差_deg_s=avg('cruise_excess'),
                回零后变化平均绝对差_deg=avg('extra_return'),轮速RMSE_rad_s=avg('wheel_rmse'),
                腿位RMSE_rad=avg('leg_rmse'),机身倾角RMSE_deg=avg('tilt_rmse'),
                机身陀螺z_RMSE_rad_s=avg('gyro_z_rmse'),开发初筛通过=sum(not x['failures'] for x in group)))
            for row in group:
                n=row['case']
                by_axis=info(root,n,key)['metrics']['details']['by_joint']
                for joint in dyn.JOINTS:
                    z=by_axis[joint]
                    joints.append(dict(时钟=root.name,试次=n,方案=key,关节=joint,
                        位置RMSE_rad=z.get('q_rmse_rad'),角速度RMSE_rad_s=z['dq_rmse_rad_s'],
                        回读与模型力矩RMSE_Nm=z['tau_rmse_reported_vs_model_nm'],状态=row['trial_status']))
    return {'方案汇总.csv':comparisons,'逐轴误差.csv':joints}


def main(out,check):
    for filename,records in collect().items():
        if not check:
            table(out/filename,records)
        actual=rows(out/filename)
        tc.require(actual==[{k:str(v) if v is not None else '' for k,v in row.items()} for row in records],
                   'summary mismatch')
        print(filename,len(actual),tc.sha(out/filename))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--folder',type=Path,default=ROOT)
    args=parser.parse_args()
    main(args.folder,args.check)
