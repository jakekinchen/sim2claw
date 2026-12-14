"""Independent simulation of controller admission. Abort at a sentinel before any gateway is created."""
import sys,json,copy,serial,tempfile,contextlib,hashlib
from pathlib import Path
def forbidden(*a,**kw):raise AssertionError('No device access')
serial.Serial.open=forbidden
from sim2claw.bench_closed_loop import LiveSession
from sim2claw.robot_bench import execute_plan,Waypoint
from sim2claw.physical_gateway import PhysicalGatewayError
from sim2claw.release_evidence import startup_assessment
out=Path(__file__).resolve().parent
src=json.loads((out.parent/'live-preflight-214613-S65uPv/preflight.json').read_text())
def check(input_record,mode):
    row=copy.deepcopy(input_record)
    class Boundary(Exception):pass
    def stop():raise Boundary
    with tempfile.TemporaryDirectory() as td:
        cfg=dict(out_dir=Path(td),record_cameras=False,use_sysid_v2=False,exclusive_ctx=contextlib.nullcontext,passive_fn=lambda _:copy.deepcopy(row),endpoint_fn=lambda:('fixture',src['follower_profile']),gateway_factory=stop,capture_factory=forbidden)
        try:
            if mode=='pickup':
                with LiveSession(**cfg):raise AssertionError('Unexpected admission')
            else:
                r=execute_plan([Waypoint('hold',None,hold_s=.10)],**cfg)
                assert not r['passed']
                return str(r['errors'][0])
        except Boundary:return 'reached inert gateway boundary'
        except PhysicalGatewayError as e:return str(e)
def run():
    case={}
    for k in ['recorded','in_band','above','other_sign','exact','partial','missing_goal','bad_position']:
        row=copy.deepcopy(src['passive'])
        if k in ('in_band','above','other_sign'):row['retained_goal_raw'][5]=2051-{'in_band':6,'above':7,'other_sign':-8}[k]
        if k=='exact':row['retained_goal_raw']=list(row['raw'])
        if k=='partial':row['torque'][2]=1;row['all_six_torque_off']=False
        if k=='missing_goal':row.pop('retained_goal_raw')
        if k=='bad_position':row['raw'][5]=-1
        case[k]=dict(assessment=startup_assessment(row)['state'],**{m:check(row,m) for m in ['pickup','waypoints']})
    for k,v in case.items():print(k,*v.values())
    output=dict(proof_class='inert replay, no gateway construction',hardware_authority=False,reference=src['completed_utc'],cases=case,
                sha256={n:hashlib.sha256(Path('src/sim2claw',n+'.py').read_bytes()).hexdigest() for n in ['robot_bench','bench_closed_loop','physical_gateway','release_evidence']})
    (out/(sys.argv[1]+'.json')).write_text(json.dumps(output,indent=2))
run()
