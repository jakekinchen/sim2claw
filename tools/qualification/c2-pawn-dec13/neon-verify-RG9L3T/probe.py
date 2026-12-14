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
            if fault in ("late_partial", "late_goal") and not faulted and "goal" in bus.log and reg=="Present_Position":
                faulted=True
                if fault=="late_partial":bus.state['Torque_Enable']['elbow_flex']=1
                else:bus.state['Goal_Position']['gripper']=2043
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
results=[trial((0,)*6,f) for f in ('late_partial','late_goal')]
print(results)
(out/'late.json').write_text(json.dumps(dict(proof_class='in-memory injection during before-enable observations',hardware_authority=False,results=results),indent=2))
