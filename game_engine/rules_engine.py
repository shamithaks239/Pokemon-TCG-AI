"""
Rules engine: defines the Action vocabulary, enumerates legal actions for
the player to move, and resolves actions against a GameState.

Action-space design
--------------------
PTCG's true action space is huge and combinatorial (which bench slot to
attach energy to, which of several attacks, which trainer targets...).
Rather than a fixed-size Discrete space with mostly-illegal actions (bad
for DQN), this engine exposes:

    get_legal_actions(game) -> list[Action]

each turn. The Gymnasium wrapper turns THAT list into a Discrete(N)
space by padding to a fixed max size and masking illegal indices -- see
ptcg_gym_env.py. This is the standard pattern for card/board games with
variable legal-action counts (as used in OpenAI Five / AlphaZero-likes).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import random

from .cards import PokemonCard, EnergyCard, TrainerCard, StatusCondition, Stage, TrainerSubtype
from .effects import apply_effect, IllegalEffect


class ActionType(Enum):
    PLAY_BASIC = auto()          # play a basic Pokemon from hand to bench/active
    EVOLVE = auto()               # evolve a Pokemon in play
    ATTACH_ENERGY = auto()
    PLAY_TRAINER = auto()
    RETREAT = auto()
    ATTACK = auto()
    END_TURN = auto()
    CHOOSE_ACTIVE = auto()        # forced replacement after knockout, or game start


@dataclass
class Action:
    type: ActionType
    hand_index: Optional[int] = None
    target_index: Optional[int] = None   # bench slot index, or attack index, etc.
    extra: Optional[dict] = None

    def __repr__(self):
        return f"Action({self.type.name}, hand={self.hand_index}, target={self.target_index}, extra={self.extra})"


# =====================================================================
# Legal action enumeration
# =====================================================================

def get_legal_actions(game, player) -> list:
    actions: list = []

    # Forced replacement takes priority over everything else.
    if player.active is None and player.bench:
        for i in range(len(player.bench)):
            actions.append(Action(ActionType.CHOOSE_ACTIVE, target_index=i))
        return actions

    for i, card in enumerate(player.hand):
        if isinstance(card, PokemonCard) and card.stage == Stage.BASIC:
            if player.active is None or len(player.bench) < game.BENCH_SIZE:
                actions.append(Action(ActionType.PLAY_BASIC, hand_index=i))

        if isinstance(card, PokemonCard) and card.stage != Stage.BASIC:
            for slot_idx, mon in enumerate([player.active] + player.bench):
                if mon and mon.name == card.evolves_from and not mon.evolved_this_turn \
                        and mon.turn_played is not None and mon.turn_played < game.turn_number:
                    actions.append(Action(ActionType.EVOLVE, hand_index=i, target_index=slot_idx))

        if isinstance(card, EnergyCard) and not player.energy_attached_this_turn:
            for slot_idx, mon in enumerate([player.active] + player.bench):
                if mon:
                    actions.append(Action(ActionType.ATTACH_ENERGY, hand_index=i, target_index=slot_idx))

        if isinstance(card, TrainerCard):
            if card.subtype == TrainerSubtype.SUPPORTER and player.supporter_played_this_turn:
                continue
            if card.subtype == TrainerSubtype.STADIUM and game.pending_stadium is not None \
                    and game.pending_stadium.name == card.name:
                continue
            if card.subtype == TrainerSubtype.TOOL:
                for slot_idx, mon in enumerate([player.active] + player.bench):
                    if mon and mon.attached_tool is None:
                        actions.append(Action(ActionType.PLAY_TRAINER, hand_index=i, target_index=slot_idx))
            else:
                actions.append(Action(ActionType.PLAY_TRAINER, hand_index=i))

    if player.active and not player.retreated_this_turn:
        cost = player.active.retreat_cost
        if len(player.active.attached_energy) >= cost and player.bench:
            for slot_idx in range(len(player.bench)):
                actions.append(Action(ActionType.RETREAT, target_index=slot_idx))

    if player.active and player.active.status not in (StatusCondition.ASLEEP, StatusCondition.PARALYZED):
        for atk_idx, attack in enumerate(player.active.attacks):
            if attack.is_gx and player.gx_used:
                continue
            if player.active.can_pay_cost(attack.cost):
                actions.append(Action(ActionType.ATTACK, target_index=atk_idx))

    actions.append(Action(ActionType.END_TURN))
    return actions


# =====================================================================
# Damage calculation
# =====================================================================

def calculate_damage(attacker: PokemonCard, defender: PokemonCard, base_damage: int) -> int:
    dmg = base_damage
    if defender.weakness_type and defender.weakness_type == attacker.pokemon_type:
        dmg = int(dmg * defender.weakness_mult)
    if defender.resistance_type and defender.resistance_type == attacker.pokemon_type:
        dmg = dmg + defender.resistance_mod
    return max(0, dmg)


# =====================================================================
# Action resolution
# =====================================================================

def apply_action(game, player, action: Action) -> dict:
    """Applies `action` for `player`. Returns an info dict the env can use
    for reward shaping (e.g. {'invalid': True} or {'damage_dealt': 40})."""
    opponent = game.other_player(player)
    info = {}

    if action.type == ActionType.CHOOSE_ACTIVE:
        mon = player.bench.pop(action.target_index)
        player.active = mon
        return info

    if action.type == ActionType.PLAY_BASIC:
        card = player.hand.pop(action.hand_index)
        card.turn_played = game.turn_number
        if player.active is None:
            player.active = card
        else:
            player.bench.append(card)
        return info

    if action.type == ActionType.EVOLVE:
        card = player.hand.pop(action.hand_index)
        mon = ([player.active] + player.bench)[action.target_index]
        # Transfer battle state (energy, damage, tool) onto the evolution.
        card.damage = mon.damage
        card.attached_energy = mon.attached_energy
        card.attached_tool = mon.attached_tool
        card.status = mon.status
        card.turn_played = mon.turn_played
        card.evolved_this_turn = True
        if mon is player.active:
            player.discard.append(_bare_copy(mon))
            player.active = card
        else:
            idx = player.bench.index(mon)
            player.discard.append(_bare_copy(mon))
            player.bench[idx] = card
        return info

    if action.type == ActionType.ATTACH_ENERGY:
        card = player.hand.pop(action.hand_index)
        mon = ([player.active] + player.bench)[action.target_index]
        mon.attached_energy.append(card)
        player.energy_attached_this_turn = True
        return info

    if action.type == ActionType.PLAY_TRAINER:
        card = player.hand.pop(action.hand_index)
        if card.subtype == TrainerSubtype.SUPPORTER:
            player.supporter_played_this_turn = True
        if card.subtype == TrainerSubtype.STADIUM:
            game.pending_stadium = card
        if card.subtype == TrainerSubtype.TOOL and action.target_index is not None:
            mon = ([player.active] + player.bench)[action.target_index]
            mon.attached_tool = card
            return info
        try:
            if card.effect_key:
                apply_effect(card.effect_key, game, player, card)
        except IllegalEffect as e:
            game.log(f"Illegal effect for {card.name}: {e}")
        if card.subtype != TrainerSubtype.STADIUM:
            player.discard.append(card)
        return info

    if action.type == ActionType.RETREAT:
        old_active = player.active
        new_active = player.bench.pop(action.target_index)
        # discard energy equal to retreat cost (simplified: discard the
        # first N attached energy; a stronger agent could choose which)
        cost = old_active.retreat_cost
        for _ in range(cost):
            if old_active.attached_energy:
                player.discard.append(old_active.attached_energy.pop(0))
        player.bench.append(old_active)
        player.active = new_active
        player.retreated_this_turn = True
        return info

    if action.type == ActionType.ATTACK:
        attacker = player.active
        attack = attacker.attacks[action.target_index]
        if attack.is_gx:
            player.gx_used = True
        defender = opponent.active
        confused_fail = False
        if attacker.status == StatusCondition.CONFUSED:
            if game.rng.random() < 0.5:
                confused_fail = True
                attacker.damage += 30  # self-damage from failed confused attack
        if not confused_fail and defender is not None:
            dmg = calculate_damage(attacker, defender, attack.damage)
            defender.damage += dmg
            info["damage_dealt"] = dmg
            if attack.effect_key:
                try:
                    apply_effect(attack.effect_key, game, player, attacker)
                except IllegalEffect as e:
                    game.log(f"Illegal attack effect: {e}")
        game.knockout_check(opponent)
        info["ended_turn"] = True
        return info

    if action.type == ActionType.END_TURN:
        info["ended_turn"] = True
        return info

    raise ValueError(f"Unhandled action type: {action.type}")


def _bare_copy(mon: PokemonCard):
    """A minimal record for the discard pile when a Pokemon evolves (the
    pre-evolution card itself goes to discard per PTCG rules)."""
    bare = mon.clone()
    return bare


# =====================================================================
# Between-turn status resolution (poison / burn / sleep / paralysis)
# =====================================================================

def resolve_end_of_turn_status(game, player):
    mon = player.active
    if mon is None:
        return
    if mon.status == StatusCondition.POISONED:
        mon.damage += 10
    if mon.status == StatusCondition.BURNED:
        mon.damage += 20
        if game.rng.random() < 0.5:
            mon.status = StatusCondition.NONE
    if mon.status == StatusCondition.PARALYZED:
        # Paralysis clears at the end of the paralyzed player's next turn.
        mon.status = StatusCondition.NONE
    if mon.status == StatusCondition.ASLEEP:
        if game.rng.random() < 0.5:
            mon.status = StatusCondition.NONE
    game.knockout_check(player)
