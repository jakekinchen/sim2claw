"""Fault injection ONLY on the in-memory servo fixture. No serial connection."""
import serial,sys,itertools,json,hashlib,pytest,collections
from pathlib import Path
def forbidden(*args, **kwargs):
    raise AssertionError("No serial access")
serial.Serial.open=forbidden
sys.path.insert(0,str(Path('tests').resolve()))
import test_goal_first_replay as fx
from sim2claw import physical_gateway as g
from sim2claw.sync_route import SyncRoute, RECALIBRATED_FOLLOWER_PROFILE
out=Path(__file__).resolve().parent
pre=json.loads((out.parent/'live-preflight-214613-S65uPv/preflight.json').read_text())['passive']
pose, goals = map(tuple,(pre['raw'],pre['retained_goal_raw']))
route=SyncRoute(RECALIBRATED_FOLLOWER_PROFILE)
def trial(bits, fault=None):
    with pytest.MonkeyPatch.context() as mp:
        gw, bus, follower, clock = fx.fixture(mp,pose,goals)
        assert type(bus) is fx.fx.ServoBus and gw.identity.follower_port=='fake-follower'
        bus.goal_write_energizes = [j for j,b in zip(g.ROBOT_JOINTS,bits,strict=True) if b]
        orig = bus.sync_read
        faulted=False
        def read(reg,**kw):
            nonlocal faulted
            if not faulted and 'goal' in bus.log and fault in ('lost_'+reg,'stale_'+reg,'drift','wrong_echo'):
                faulted=True
                if fault.startswith("lost_"):raise ConnectionError("injected loss "+reg)
                if fault.startswith('stale_'):clock.sleep(.17)
                if fault=='drift':bus.shift([0,0,0,0,0,2])
                if fault=='wrong_echo':bus.state['Goal_Position']['gripper']=2043
            return orig(reg,**kw)
        bus.sync_read=read
        err=None
        try:
            gw.arm_digital_leader(route=route,expected_start_raw=pose,preview_retained_raw=goals,sync_stale_goals_to_measured=fault!='default')
        except g.PhysicalGatewayError as ex:
            err=str(ex)
        finally:
            gw.close()
        return dict(mask=''.join(map(str,bits)), fault=fault, errored=err is not None, error=err,
                    disabled=fx.fx.all_off(bus),disconnected=not bus.is_connected,goals=bus.log.count('goal'),
                    enables=bus.log.count('write Torque_Enable=1'),fault_injected=faulted)
masks=[trial(x) for x in itertools.product([0,1],repeat=6)]
faults=[trial((0,)*6,k) for k in ('default','drift','wrong_echo')+tuple(a+"_"+b for a in ('lost','stale') for b in ('Torque_Enable','Goal_Position','Present_Position'))]
data=dict(proof_class="in-memory ServoBus and production gateway only",hardware_authority=False,sha256=hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(),masks=masks,faults=faults)
(out/'masks.json').write_text(json.dumps(data,indent=2))
print(collections.Counter((r['errored'],r['enables'],r['error']) for r in masks))
for r in faults: print(r['fault'],r['enables'],r['error'])
assert all(x['disabled'] and x['disconnected'] for x in masks+faults)
assert all(x['goals']==1 and x['enables']==int(x['mask']=='000000') and x['errored']==(x['mask'] not in ('000000','111111')) for x in masks)
assert all(x['errored'] and x['enables']==0 and (x['fault_injected'] if x['fault']!='default' else x['goals']==0) for x in faults)

