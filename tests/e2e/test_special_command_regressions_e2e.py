"""Native regressions for special attackers and actual spell effects."""
import os
import json
import pytest
from tests.e2e.test_base_abilities_e2e import _home, _install, _wait
from tests.helpers.drive import drive

pytestmark=pytest.mark.skipif(os.environ.get('SC2BENCH_E2E')!='1',reason='real SC2 opt-in')


@pytest.mark.parametrize("race,kind", [("terran", "MARINE"), ("protoss", "STALKER"), ("zerg", "HYDRALISK")])
@pytest.mark.parametrize("map_name", ["AcropolisLE", "KairosJunctionLE"])
def test_beam_keeps_contact_and_fire_resumes_after_landing(monkeypatch, tmp_path, race, kind, map_name):
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.buff_id import BuffId as B
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sharpy.combat import MoveType
    from sharpy.managers.core.roles import UnitTask
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.acts import ActCombatMission
    from sc2bench_env.backends.sharpy.combat_observation import observe_group_activity

    mission = ActCombatMission("attack", "zone_2", {kind.lower(): 1})
    state = {}
    samples = []

    async def collect(act):
        ai = act.ai
        if not state:
            await ai.client.debug_control_enemy()
            await mission.start(act.knowledge)
            state["started"] = True
        elif "spawned" not in state and ai.time >= 1.5:
            point = ai.start_location.towards(ai.game_info.map_center, 5)
            await ai.client.debug_create_unit([[U.PHOENIX, 1, point, 2], [U[kind], 1, point, 1]])
            state["spawned"] = True
        elif "spawned" in state:
            troops, phoenix = ai.units(U[kind]), ai.enemy_units(U.PHOENIX)
            if not troops or not phoenix:
                return
            if not mission._bound:
                await ai.client.debug_set_unit_value([phoenix.first.tag], 1, 150)
                phoenix.first(A.GRAVITONBEAM_GRAVITONBEAM, troops.first)
                mission._tags = list(troops.tags)
                mission._bound = True
                mission._reserved_tags().update(troops.tags)
            act.roles.set_tasks(UnitTask.Reserved, troops)
            facts = observe_group_activity(troops, ai.enemy_units, [], unit_values=act.unit_values)
            lifted = B.GRAVITONBEAM in troops.first.buffs
            samples.append((lifted, facts, troops.first.weapon_cooldown))
            await mission._drive_combat(troops, phoenix.first.position, MoveType.Assault)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="protoss", opponent="veryeasy",
                                map_name=map_name, seed=3, game_time_limit_seconds=35))
        drive(env, [_wait(15)])
        during = [i for i, (lifted, _, _) in enumerate(samples) if lifted]
        assert during
        for i in during:
            facts = samples[i][1]
            assert facts["visible_enemy_nearby"]["units"] > 0
            assert "target_in_range" not in facts
        assert any(facts.get("target_in_range") and cooldown > 0
                   for _, facts, cooldown in samples[during[-1] + 1:])
    finally:
        env.close()


@pytest.mark.parametrize('flying',[False,True])
def test_carrier_target_command_is_sent_to_engine(monkeypatch,tmp_path,flying):
    from sc2bench_env import Environment,EpisodeConfig
    from sc2.ids.unit_typeid import UnitTypeId as U
    state={'spawned':False,'result':None,'native_attack_seen':False}
    async def collect(act):
        if not state['spawned']:
            home=_home(act)
            await act.ai.client.debug_create_unit([[U.CARRIER,1,home,act.ai.player_id],
                [U.VIKINGFIGHTER if flying else U.MARINE,1,home.towards(act.ai.game_info.map_center,6),2]])
            state['spawned']=True
        carriers=act.ai.units(U.CARRIER)
        enemies=act.ai.enemy_units.of_type({U.VIKINGFIGHTER if flying else U.MARINE})
        if carriers and enemies and state['result'] is None:
            carrier=carriers.first
            state['result']=carrier.attack(enemies.first)
        for carrier in carriers:
            state['native_attack_seen'] |= any('ATTACK' in o.ability.id.name for o in carrier.orders)
    _install(monkeypatch,collect)
    env=Environment('sharpy',record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race='protoss',opponent='veryeasy',game_time_limit_seconds=90,seed=1))
        for _ in range(6):
            obs,feedback,done,_=drive(env,[_wait(1)])
            assert not done
            assert not [e for e in feedback.events if e.get('type')=='execution_warning' and e.get('unit_type')=='carrier']
            if state['native_attack_seen']:break
        assert state['result'] is True and state['native_attack_seen'],state
    finally:env.close()


@pytest.mark.parametrize('race,unit_name',[('terran','VIKINGFIGHTER'),('protoss','PHOENIX'),('zerg','CORRUPTOR')])
def test_air_only_attacker_targets_and_damages_colossus(monkeypatch,tmp_path,race,unit_name):
    from sc2bench_env import Environment,EpisodeConfig
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.ids.ability_id import AbilityId as A
    from sc2bench_env.backends.sharpy.bot import BenchBot
    kind=getattr(U,unit_name)
    public_name='viking' if kind==U.VIKINGFIGHTER else unit_name.lower()
    state={'spawned':False,'dispatched':False,'target_attacks':0,'target_attack_rejections':0,
           'enemy_spawned':False,'shield_health_start':None,'damage':0,'forms':set(),
           'commands':[],'native_errors':[],'production_point_attacks':0,'probe_active':False,
           'probe_attempted':False,'probe_result':None,'production_damage_before_probe':None,
           'native_target_order_seen':False}
    original_do=BenchBot.do
    def observed_do(ai,action,*args,**kwargs):
        result=original_do(ai,action,*args,**kwargs)
        if (state['dispatched'] and action.unit.type_id==kind and action.ability in {A.ATTACK,A.ATTACK_ATTACK}
                and getattr(action.target,'type_id',None)==U.COLOSSUS):
            state['target_attacks' if result else 'target_attack_rejections']+=1
            state['commands'].append({'seconds':float(ai.time),'ability':action.ability.name,
                                      'accepted':bool(result),'target':action.target.tag,
                                      'source':'explicit_native_probe' if state['probe_active'] else 'production_micro'})
        elif (state['dispatched'] and result and action.unit.type_id==kind
              and action.ability in {A.ATTACK,A.ATTACK_ATTACK} and not state['probe_active']):
            state['production_point_attacks']+=1
        return result
    monkeypatch.setattr(BenchBot,'do',observed_do)
    async def collect(act):
        if not state['spawned']:
            natural=act.zone_manager.own_natural.center_location
            await act.ai.client.debug_control_enemy()
            await act.ai.client.debug_create_unit([[kind,3,natural.towards(_home(act),8),act.ai.player_id]])
            state['spawned']=True
        if state['dispatched'] and not state['enemy_spawned']:
            # Avoid automatic home defense reserving fighters before the public dispatch.
            await act.ai.client.debug_create_unit([[U.COLOSSUS,1,
                act.zone_manager.own_natural.center_location,2 if act.ai.player_id==1 else 1]])
            state['enemy_spawned']=True
        state['forms'].update(u.type_id.name for u in act.ai.units(kind))
        enemies=act.ai.enemy_units(U.COLOSSUS)
        for enemy in enemies:
            total=enemy.health+enemy.shield
            if state['shield_health_start'] is None:state['shield_health_start']=total
            elif state['shield_health_start'] is not None:
                state['damage']=max(state['damage'],state['shield_health_start']-total)
            for fighter in act.ai.units(kind):
                state['native_target_order_seen'] |= any(o.target==enemy.tag for o in fighter.orders)
            if kind==U.PHOENIX and state['damage']>0 and not state['probe_attempted']:
                # Phoenix micro normally issues point attacks, not targeted attacks.
                # First prove unmodified mission micro deals damage; then separately
                # exercise the native targeted-command guard with a single probe.
                state['production_damage_before_probe']=state['damage']
                state['native_target_order_seen']=False
                state['probe_active']=True
                state['probe_result']=act.ai.units(kind).first.attack(enemy)
                state['probe_active']=False
                state['probe_attempted']=True
        state['native_errors'].extend({'ability':e.ability_id,'result':e.result}
                                      for e in act.ai.state.action_errors)
    _install(monkeypatch,collect)
    env=Environment('sharpy',record_dir=tmp_path)
    try:
        obs=env.reset(EpisodeConfig(race=race,enemy_race='protoss',opponent='veryeasy',
                                    map_name='KairosJunctionLE',game_time_limit_seconds=90,seed=1))
        for _ in range(8):
            obs,feedback,done,_=drive(env,[_wait(1)])
            assert not done
            if obs.own_forces.free.get(public_name,0)>=3:break
        assert obs.own_forces.free.get(public_name,0)==3,state
        state['dispatched']=True
        natural=next(z['zone_id'] for z in obs.zone_state if z['zone_role']=='own_natural')
        obs,feedback,done,_=drive(env,[{'name':'dispatch_group','arguments':{
            'source':'group_0','units':{public_name:3},'order':'attack','target':natural}},_wait(2)])
        assert not done and feedback.receipts[0].result=='accepted',feedback
        for _ in range(10):
            if state['target_attacks']>0 and state['damage']>0 and state['native_target_order_seen']:break
            obs,feedback,done,_=drive(env,[_wait(1)])
            assert not done
        assert state['target_attacks']>0 and state['damage']>0,state
        assert state['target_attack_rejections']==0,state
        assert state['native_target_order_seen'],state
        assert not state['native_errors'],state
        if kind==U.PHOENIX:
            assert state['production_point_attacks']>0 and state['production_damage_before_probe']>0,state
            assert state['probe_result'] is True,state
        assert kind.name in state['forms'],state
    finally:
        (tmp_path/'colossus_evidence.json').write_text(json.dumps(state,indent=2,default=list),encoding='utf-8')
        env.close()


def test_viper_consume_drains_structure_and_restores_energy(monkeypatch,tmp_path):
    from sc2bench_env import Environment,EpisodeConfig
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.ids.ability_id import AbilityId as A
    from sc2bench_env.backends.sharpy.bot import BenchBot
    from sc2bench_env.backends.sharpy.zerg_micro import MicroViperSafe
    state={'spawned':False,'energy_reset':False,'energy_start':None,'started_at':None,
           'structure_tag':None,'health_start':None,'health_drop':0,'energy_peak':0,
           'elapsed':0,'orders':set(),'consume_commands':0,'consume_rejections':0,'commands':[],
           'native_errors':[],'dispatched':False,'nearby_hatchery_spawned':False,
           'original_hatchery_tag':None,'micro_trace':[]}
    original_do=BenchBot.do
    def observed_do(ai,action,*args,**kwargs):
        result=original_do(ai,action,*args,**kwargs)
        if action.unit.type_id==U.VIPER and action.ability==A.VIPERCONSUMESTRUCTURE_VIPERCONSUME:
            state['consume_commands' if result else 'consume_rejections']+=1
            state['commands'].append({'seconds':float(ai.time),'ability':action.ability.value,
                                     'accepted':bool(result),'target':getattr(action.target,'tag',None)})
        return result
    monkeypatch.setattr(BenchBot,'do',observed_do)
    original_solve=MicroViperSafe.unit_solve_combat
    def observed_solve(micro,unit,command):
        state['micro_trace'].append({'seconds':float(micro.ai.time),'energy':float(unit.energy),
            'move_type':micro.move_type.name,
            'consume_available':micro.cd_manager.is_ready(unit.tag,A.VIPERCONSUMESTRUCTURE_VIPERCONSUME),
            'hatcheries':[{'tag':h.tag,'distance':unit.distance_to(h),'health':float(h.health)}
                          for h in micro.ai.townhalls]})
        return original_solve(micro,unit,command)
    monkeypatch.setattr(MicroViperSafe,'unit_solve_combat',observed_solve)
    async def collect(act):
        if not state['spawned']:
            # The existing home Hatchery cannot decay off creep. No hostile unit is spawned.
            hatchery=act.ai.townhalls.ready.first
            state['structure_tag']=hatchery.tag
            state['original_hatchery_tag']=hatchery.tag
            await act.ai.client.debug_create_unit([[U.VIPER,1,
                hatchery.position.towards(act.ai.game_info.map_center,4),act.ai.player_id]])
            state['spawned']=True
        for viper in act.ai.units(U.VIPER):
            if state['dispatched'] and not state['nearby_hatchery_spawned']:
                # Free support units rally away from the starting Hatchery.
                # Give the active mission a legal, nondecaying structure at its
                # actual position, instead of relying on that initial distance.
                await act.ai.client.debug_create_unit([[U.HATCHERY,1,viper.position,act.ai.player_id]])
                state['nearby_hatchery_spawned']=True
            for hatchery in act.ai.townhalls:
                if hatchery.tag!=state['original_hatchery_tag'] and state['structure_tag']!=hatchery.tag:
                    state['structure_tag']=hatchery.tag
                    state['health_start']=float(hatchery.health)
            if not state['energy_reset']:
                # SC2 interprets debug value zero as refill-to-maximum; use nonzero 1.
                await act.ai.client.debug_set_unit_value([viper.tag],1,1)
                state['energy_reset']=True
            elif state['energy_start'] is None:
                # Observe the low-energy debug change from SC2 before dispatching.
                state['energy_start']=float(viper.energy)
                state['started_at']=float(act.ai.time)
            if state['energy_start'] is not None:
                state['energy_peak']=max(state['energy_peak'],float(viper.energy))
                state['elapsed']=float(act.ai.time)-state['started_at']
            state['orders'].update(o.ability.id.name for o in viper.orders)
        for building in act.ai.townhalls:
            if building.tag!=state['structure_tag']:continue
            if not state['dispatched']:state['health_start']=float(building.health)
            elif state['health_start'] is not None:
                state['health_drop']=max(state['health_drop'],state['health_start']-float(building.health))
        state['native_errors'].extend({'ability':e.ability_id,'result':e.result}
                                      for e in act.ai.state.action_errors)
    _install(monkeypatch,collect)
    env=Environment('sharpy',record_dir=tmp_path)
    try:
        obs=env.reset(EpisodeConfig(race='zerg',opponent='veryeasy',map_name='KairosJunctionLE',
                                    game_time_limit_seconds=90,seed=1))
        for _ in range(8):
            obs,feedback,done,_=drive(env,[_wait(1)])
            assert not done
            if obs.own_forces.free.get('viper',0)==1 and state['energy_start'] is not None:break
        assert obs.own_forces.free.get('viper',0)==1 and state['energy_start']<3,state
        assert state['health_start']>=300,state
        state['dispatched']=True
        main=next(z['zone_id'] for z in obs.zone_state if z['zone_role']=='own_main')
        obs,feedback,done,_=drive(env,[{'name':'dispatch_group','arguments':{
            'source':'group_0','units':{'viper':1},'order':'defend','target':main}},_wait(2)])
        assert not done and feedback.receipts[0].result=='accepted',feedback
        for _ in range(10):
            # Even a deliberately generous 1 energy/s passive baseline cannot explain this gain.
            if state['health_drop']>80 and state['energy_peak']-state['energy_start']>state['elapsed']+10:break
            obs,feedback,done,_=drive(env,[_wait(1)])
            assert not done
        assert state['health_drop']>80,state
        assert state['energy_peak']-state['energy_start']>state['elapsed']+10,state
        assert state['consume_commands']>0,state
        assert state['consume_rejections']==0,state
        assert not state['native_errors'],state
        assert all(c['target']==state['structure_tag'] for c in state['commands']),state
    finally:
        (tmp_path/'viper_consume_evidence.json').write_text(json.dumps(state,indent=2,default=list),encoding='utf-8')
        env.close()
