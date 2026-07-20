"""
Card class hierarchy for the Pokemon TCG rules engine.

Design notes
------------
- `Card` is the abstract base. Everything in a deck/hand/discard is a Card.
- `PokemonCard`, `EnergyCard`, `TrainerCard` are the three real PTCG card
  supertypes. TrainerCard further splits into Item / Supporter / Stadium / Tool.
- PokemonCard carries battle-relevant state (damage counters, attached
  energy, status conditions, evolution stage) directly on the instance,
  since each physical card in play is a unique object even if two decks
  contain "the same" card by name.
- `prize_value` generalizes basic/EX/GX/V/VMAX/VSTAR knockout prize rules
  (1 prize normally, 2 for most "big" mechanics, 3 for VMAX) without
  hardcoding a rules table -- it's read straight from the dataset.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import itertools

_id_counter = itertools.count()


class EnergyType(str, Enum):
    GRASS = "Grass"
    FIRE = "Fire"
    WATER = "Water"
    LIGHTNING = "Lightning"
    PSYCHIC = "Psychic"
    FIGHTING = "Fighting"
    DARKNESS = "Darkness"
    METAL = "Metal"
    FAIRY = "Fairy"
    DRAGON = "Dragon"
    COLORLESS = "Colorless"


class StatusCondition(str, Enum):
    NONE = "None"
    POISONED = "Poisoned"
    BURNED = "Burned"
    ASLEEP = "Asleep"
    PARALYZED = "Paralyzed"
    CONFUSED = "Confused"


class Stage(str, Enum):
    BASIC = "Basic"
    STAGE_1 = "Stage1"
    STAGE_2 = "Stage2"
    # V / GX / EX line pokemon are still a "stage" for evolution purposes;
    # the is_gx / is_v flags on PokemonCard capture the special mechanics.


class TrainerSubtype(str, Enum):
    ITEM = "Item"
    SUPPORTER = "Supporter"
    STADIUM = "Stadium"
    TOOL = "Tool"


@dataclass
class Attack:
    name: str
    cost: list  # list[EnergyType] - required energy to use this attack
    damage: int = 0
    effect_key: Optional[str] = None  # key into the effects registry
    is_gx: bool = False  # GX attacks: once per game, per official rules


@dataclass
class Ability:
    name: str
    effect_key: Optional[str] = None
    # trigger: "on_play", "activated", "passive" -- interpreted by rules_engine
    trigger: str = "activated"


class Card:
    """Abstract base for any card. Never instantiated directly."""

    def __init__(self, name: str, card_id: Optional[str] = None):
        self.name = name
        self.card_id = card_id or f"card_{next(_id_counter)}"
        # `instance_id` uniquely identifies THIS physical copy once it enters
        # a deck, distinct from card_id which identifies the printed card.
        self.instance_id = f"inst_{next(_id_counter)}"

    def clone(self) -> "Card":
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.__class__.__name__} {self.name} ({self.instance_id})>"


class EnergyCard(Card):
    def __init__(self, name: str, energy_type: EnergyType, card_id=None,
                 provides: Optional[list] = None):
        super().__init__(name, card_id)
        self.energy_type = EnergyType(energy_type)
        # Special energy can provide more than one type/count; default basic
        # energy provides exactly one unit of its own type.
        self.provides = provides or [self.energy_type]

    def clone(self) -> "EnergyCard":
        return EnergyCard(self.name, self.energy_type, self.card_id, list(self.provides))


class TrainerCard(Card):
    def __init__(self, name: str, subtype: TrainerSubtype, card_id=None,
                 effect_key: Optional[str] = None, text: str = ""):
        super().__init__(name, card_id)
        self.subtype = TrainerSubtype(subtype)
        self.effect_key = effect_key
        self.text = text

    def clone(self) -> "TrainerCard":
        return TrainerCard(self.name, self.subtype, self.card_id, self.effect_key, self.text)


class PokemonCard(Card):
    def __init__(
        self,
        name: str,
        stage: Stage,
        hp: int,
        pokemon_type: EnergyType,
        attacks: list[Attack],
        card_id: Optional[str] = None,
        evolves_from: Optional[str] = None,
        weakness_type: Optional[EnergyType] = None,
        weakness_mult: float = 2.0,
        resistance_type: Optional[EnergyType] = None,
        resistance_mod: int = -30,
        retreat_cost: int = 1,
        abilities: Optional[list[Ability]] = None,
        is_gx: bool = False,
        is_v: bool = False,
        is_vmax: bool = False,
        is_ex: bool = False,
        prize_value: Optional[int] = None,
    ):
        super().__init__(name, card_id)
        self.stage = Stage(stage)
        self.max_hp = hp
        self.pokemon_type = EnergyType(pokemon_type)
        self.attacks = attacks
        self.evolves_from = evolves_from
        self.weakness_type = EnergyType(weakness_type) if weakness_type else None
        self.weakness_mult = weakness_mult
        self.resistance_type = EnergyType(resistance_type) if resistance_type else None
        self.resistance_mod = resistance_mod
        self.retreat_cost = retreat_cost
        self.abilities = abilities or []
        self.is_gx = is_gx
        self.is_v = is_v
        self.is_vmax = is_vmax
        self.is_ex = is_ex

        if prize_value is not None:
            self.prize_value = prize_value
        elif is_vmax:
            self.prize_value = 3
        elif is_gx or is_v or is_ex:
            self.prize_value = 2
        else:
            self.prize_value = 1

        # ---- in-play battle state (reset when card leaves play) ----
        self.damage = 0
        self.attached_energy: list[EnergyCard] = []
        self.attached_tool: Optional[TrainerCard] = None
        self.status = StatusCondition.NONE
        self.evolved_this_turn = False
        self.gx_attack_used = False  # once-per-game flag, tracked per-player really
        self.turn_played = None  # int turn number this card entered play (evolution-speed rule)

    @property
    def current_hp(self) -> int:
        return max(0, self.max_hp - self.damage)

    @property
    def is_knocked_out(self) -> bool:
        return self.current_hp <= 0

    def energy_count_by_type(self) -> dict:
        counts: dict = {}
        for e in self.attached_energy:
            for t in e.provides:
                counts[t] = counts.get(t, 0) + 1
        return counts

    def can_pay_cost(self, cost: list) -> bool:
        available = self.energy_count_by_type()
        need_colorless = 0
        specific = {}
        for c in cost:
            if c == EnergyType.COLORLESS:
                need_colorless += 1
            else:
                specific[c] = specific.get(c, 0) + 1

        remaining = dict(available)
        for etype, n in specific.items():
            have = remaining.get(etype, 0)
            if have < n:
                return False
            remaining[etype] = have - n

        total_left = sum(remaining.values())
        return total_left >= need_colorless

    def clone(self) -> "PokemonCard":
        new = PokemonCard(
            self.name, self.stage, self.max_hp, self.pokemon_type,
            self.attacks, self.card_id, self.evolves_from,
            self.weakness_type, self.weakness_mult,
            self.resistance_type, self.resistance_mod, self.retreat_cost,
            self.abilities, self.is_gx, self.is_v, self.is_vmax, self.is_ex, self.prize_value,
        )
        return new

    def reset_battle_state(self):
        self.damage = 0
        self.attached_energy = []
        self.attached_tool = None
        self.status = StatusCondition.NONE
        self.evolved_this_turn = False
