"""Explicit combat actions that need platform-level handling."""
from sc2.position import Point2
from sharpy.combat.action import Action, NoAction


class SafetyRetreatAction(Action):
    """A specialized micro's safe withdrawal or shelter, before station rules."""

    def __init__(self, destination: Point2):
        super().__init__(destination, False)
        self.is_final = True


class NativeChannelNoAction(NoAction):
    """Preserve a native channel or acquisition order observed by micro."""
