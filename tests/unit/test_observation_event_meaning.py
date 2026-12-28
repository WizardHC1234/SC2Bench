"""Clarify actual recorded field meanings without changing event payloads."""
from sc2bench_env.interface.observation_text import brief_change_lines, event_lines, resource_lines


def test_completed_training_count_is_a_request_count_not_a_turn_delta():
    event = {"type": "train_completed", "target": "marine", "count": 4}
    text = "\n".join(event_lines([event]))
    assert "Order quantity: 4" in text
    assert brief_change_lines([event], [], 0) == ["Training order completed: marine x4 total"]
    assert event == {"type": "train_completed", "target": "marine", "count": 4}


def test_pair_production_distinguishes_requested_size_from_actual_output():
    event = dict(type="train_completed", target="zergling", count=3, requested_count=3,
                 actual_produced=4, production_batch_size=2, mechanism="larva")
    assert brief_change_lines([event], [], 0) == ["Training order completed: zergling x3 total (produced 4)"]
    text = "\n".join(event_lines([event]))
    assert "Order quantity: 3" in text and "Actual produced: 4" in text


def test_retreat_does_not_restate_attack_or_imply_survival():
    order = dict(type="group_order_updated", group="group_2", action="retreat", style="attack", target=None)
    ended = dict(type="combat_ended", group="group_2", style="attack", target="zone_15",
                 units={"roach": 34}, end_reason="force_destroyed")
    assert brief_change_lines([order], [], 0) == ["group_2 retreat ordered"]
    assert brief_change_lines([order, ended], [], 0) == ["group_2 retreat ordered", "group_2 destroyed"]
    arrived = dict(ended, end_reason="withdrawn", event_id=17, game_time_seconds=90)
    assert brief_change_lines([arrived], [], 0) == ["group_2 withdrawn"]
    assert event_lines([arrived]) == ["1. group_2 withdrawn [#17 @ 01:30]"]
    assert arrived["units"] == {"roach": 34} and arrived["target"] == "zone_15"


def test_explicit_retreat_destination_and_recall_pending_remain_distinct():
    order = dict(type="group_order_updated", group="group_1", action="retreat", style="defend", target="zone_0")
    arrived = dict(order, action="combat", reason="withdrawal_arrived")
    assert brief_change_lines([order, arrived], [], 0) == [
        "group_1 retreat ordered to zone_0", "group_1 retreat completed, defend order active at zone_0",
    ]
    recall = dict(type="group_order_updated", group="group_1", action="retreat", method="recall", status="pending")
    text = "\n".join(brief_change_lines([recall], [], 0))
    assert "recall" in text and "pending" in text and "withdrawn" not in text


def test_withdrawn_group_composition_is_not_presented_as_losses():
    event = {"type": "combat_ended", "units": {"medivac": 4}, "end_reason": "withdrawn"}
    text = "\n".join(event_lines([event]))
    assert "Requested units: medivac 4" in text and "End reason: withdrawn" in text
    assert "loss" not in text.lower()
    assert event["units"] == {"medivac": 4}


def test_destroyed_group_composition_is_labelled_as_requested_not_current():
    event = {"type": "combat_ended", "units": {"battlecruiser": 22}, "end_reason": "force_destroyed"}
    text = "\n".join(event_lines([event]))
    assert "Requested units: battlecruiser 22" in text
    assert event["units"] == {"battlecruiser": 22}


def test_other_event_unit_labels_are_preserved():
    text = "\n".join(event_lines([{"type": "combat_started", "units": {"marine": 4}}]))
    assert "Units: marine 4" in text
    assert "Requested units:" not in text


def test_deposits_and_own_gas_structures_are_explicit():
    text = "\n".join(resource_lines([{"zone_id": "zone_15", "minerals_remaining": 2690,
        "vespene_remaining": 1752, "owned_gas_structure_count": 0, "available_geyser_slots": 0}]))
    assert text.startswith("Base resources:")
    assert "gas structures 0" in text
