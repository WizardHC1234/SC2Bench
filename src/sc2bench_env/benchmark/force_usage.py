"""Experimental candidate functions, not adopted metrics for the current cohort.

The caller supplies a complete live, ready military tag->value inventory from
replay events at each time. This module does not infer unit value from surviving
group counts, and never starts the game. Values use the same military scope and
cost snapshot as UCD. Missing force trace or incomplete inventory is not zero.
"""
from __future__ import annotations
from copy import deepcopy
import math

ROLES=('outward_attack','defense','withdrawal','other_control','attack_target_unknown')


def task_role(group):
    if group.get('phase')=='withdrawing':
        return 'withdrawal'
    if group.get('style')=='defend':
        return 'defense'
    if group.get('style')=='attack':
        return {'home':'defense','away':'outward_attack'}.get(
            group.get('target_relation'),'attack_target_unknown')
    return 'other_control'


class ForceTrace:
    """Reconstruct group membership from compact change records."""
    def __init__(self):
        self.available=False
        self.groups={}

    def profile(self,army_values):
        return force_profile(self.groups,army_values,trace_available=self.available)

    def apply(self,row):
        events=[]
        if row.get('combat_trace'):
            self.available=True
        for update in row.get('combat_updates',[]):
            task_id=str(update['task_id'])
            before=deepcopy(self.groups.get(task_id,{}))
            group=self.groups.setdefault(task_id,{'member_tags':set()})
            for name in update.get('fields_removed',[]):
                group.pop(name,None)
            group['member_tags'].update(int(x) for x in update.get('members_added',[]))
            group['member_tags'].difference_update(int(x) for x in update.get('members_removed',[]))
            for name,value in update.items():
                if name not in {'task_id','members_added','members_removed','fields_removed'}:
                    group[name]=deepcopy(value)
            kinds=[]
            if group.get('assigned') and not before.get('assigned'):
                kinds.append('assignment')
            if before and before.get('target')!=group.get('target'):
                kinds.append('target_change')
            if before and before.get('style')!=group.get('style'):
                kinds.append('posture_change')
            if update.get('members_added') and before.get('assigned'):
                kinds.append('membership_addition')
            if update.get('members_removed'):
                kinds.append('membership_removal')
            if group.get('phase')=='withdrawing' and before.get('phase')!='withdrawing':
                kinds.append('withdrawal')
            if group.get('end_reason') and before.get('end_reason')!=group.get('end_reason'):
                kinds.append('completion')
            for kind in kinds:
                events.append({'time':row['game_time_seconds'],'task_id':task_id,
                               'event':kind,'state':deepcopy(group)})
        for task_id in row.get('combat_groups_removed',[]):
            self.groups.pop(str(task_id),None)
        return events


def force_profile(groups,army_values,*,trace_available=True):
    """Compute value shares and target concentration for one game-time instant.

    Replay deaths exclude stale tags still present in executor bookkeeping.
    Same-target groups are merged, so splitting one group into two at the same
    target cannot manufacture a distributed strategy. A tag assigned to multiple
    active missions invalidates the sample instead of being double counted.
    """
    if not trace_available or army_values is None:
        return {'available':False,'reason':'missing_force_trace_or_inventory'}
    values={int(tag):float(value) for tag,value in army_values.items()}
    if any(not math.isfinite(v) or v<0 for v in values.values()):
        raise ValueError('Military values must be finite and nonnegative')
    total=sum(values.values())
    if total<=0:
        return {'available':False,'reason':'no_ready_military_value'}
    amounts=dict.fromkeys(ROLES,0.0)
    used=set();targets={}
    for task_id,group in groups.items():
        if not group.get('assigned') or group.get('end_reason'):
            continue
        if not group.get('membership_known'):
            return {'available':False,'reason':'unknown_membership','task_id':task_id}
        tags=set(int(x) for x in group.get('member_tags',())) & set(values)
        overlap=tags & used
        if overlap:
            return {'available':False,'reason':'duplicate_group_membership','tags':sorted(overlap)}
        used.update(tags)
        value=sum(values[x] for x in tags)
        role=task_role(group)
        amounts[role]+=value
        if role=='outward_attack':
            target=group.get('target')
            if target is None:
                return {'available':False,'reason':'missing_outward_target'}
            targets[str(target)]=targets.get(str(target),0.0)+value
    amounts['other_control']+=sum(values[x] for x in set(values)-used)
    attack_total=sum(targets.values())
    return {'available':True,'military_value':total,
            'role_shares':{k:v/total for k,v in amounts.items()},
            'outward_target_concentration':max(targets.values())/attack_total if attack_total>0 else None,
            'outward_target_shares':{k:v/attack_total for k,v in targets.items()} if attack_total>0 else {}}


def deployment_share(group,army_values):
    """Value actually assigned at an event / whole ready military value then."""
    if army_values is None or not group.get('membership_known'):
        return None
    values={int(tag):float(value) for tag,value in army_values.items()}
    if any(not math.isfinite(value) or value<0 for value in values.values()):
        raise ValueError('Military values must be finite and nonnegative')
    total=sum(values.values())
    if total<=0 or not group.get('assigned'):
        return None
    return sum(values.get(int(tag),0) for tag in set(group.get('member_tags',()))) / total
