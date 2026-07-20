"""
Pluggable effect registry.

PTCG has hundreds of uniquely-worded Trainer/Ability/attack effects
("Draw 3 cards", "Search your deck for a Pokemon", "Switch the Defending
Pokemon", ...). Rather than hardcode all of them (a content-authoring
problem, not an RL/architecture one), effects are looked up by a string
key (`effect_key`, set on the card via your dataset) and dispatched to a
Python function here.

To add a new card's effect:
    1. In your dataset, set effect_key="my_new_effect" on that card.
    2. Register a function below with @register_effect("my_new_effect").

Each effect function receives `(game, acting_player, source_card)` and
mutates `game` (a GameState) directly. Return value is ignored -- effects
signal illegality by raising `IllegalEffect` before mutating anything
irreversible where possible.
"""

from __future__ import annotations
import random


class IllegalEffect(Exception):
    pass


_REGISTRY = {}


def register_effect(key: str):
    def deco(fn):
        _REGISTRY[key] = fn
        return fn
    return deco


def apply_effect(key: str, game, player, source_card):
    fn = _REGISTRY.get(key)
    if fn is None:
        # Unknown / not-yet-implemented effect: no-op rather than crash,
        # so an incomplete dataset doesn't hard-fail training. Logged so
        # you can see what still needs implementing.
        game.log(f"[effects] WARNING: no implementation for effect_key='{key}', skipping.")
        return
    fn(game, player, source_card)


# ---------------------------------------------------------------------
# Example effect implementations -- extend this section for your set.
# ---------------------------------------------------------------------

@register_effect("draw_cards_2")
def _draw_2(game, player, source_card):
    game.draw_cards(player, 2)


@register_effect("draw_cards_3")
def _draw_3(game, player, source_card):
    game.draw_cards(player, 3)


@register_effect("heal_all_30")
def _heal_all_30(game, player, source_card):
    for mon in [player.active] + player.bench:
        if mon:
            mon.damage = max(0, mon.damage - 30)


@register_effect("heal_active_full")
def _heal_active_full(game, player, source_card):
    if player.active:
        player.active.damage = 0
        player.active.status = player.active.status.__class__.NONE


@register_effect("discard_random_energy_opponent")
def _discard_random_energy(game, player, source_card):
    opp = game.other_player(player)
    if opp.active and opp.active.attached_energy:
        idx = random.randrange(len(opp.active.attached_energy))
        opp.active.attached_energy.pop(idx)


@register_effect("search_deck_basic_pokemon_to_hand")
def _search_basic(game, player, source_card):
    from .cards import Stage
    for i, c in enumerate(player.deck):
        if hasattr(c, "stage") and c.stage == Stage.BASIC:
            player.hand.append(player.deck.pop(i))
            random.shuffle(player.deck)
            return
    random.shuffle(player.deck)


@register_effect("switch_defending_pokemon")
def _switch_defending(game, player, source_card):
    opp = game.other_player(player)
    if not opp.bench:
        raise IllegalEffect("Opponent has no benched Pokemon to switch in.")
    # Simplest legal choice: promote the first bench slot. A smarter agent
    # could later choose via an action parameter instead of this default.
    new_active = opp.bench.pop(0)
    opp.bench.append(opp.active)
    opp.active = new_active
