"""
Deck construction helpers.

`random_legal_deck` builds a 60-card deck that satisfies the two rules
that actually matter for the engine to function:
  1. At least one Basic Pokemon (so the opening hand mulligan can succeed
     and the player has something to put active).
  2. Any evolution card included has its pre-evolution in the same deck
     with turns to grow into it (handled at draft time, not enforced
     strictly here -- if you draw a Stage 2 with no Stage 1 in hand yet
     it's simply unplayable that turn, matching real gameplay).

It does NOT enforce the official "max 4 copies of any card (except
basic Energy)" and 60-card rules strictly by default, but both are
available as toggles since you'll want them once you're building real
decks rather than smoke-testing the engine.
"""

from __future__ import annotations
import random
from .cards import PokemonCard, EnergyCard, TrainerCard, Stage


def random_legal_deck(pool: dict, size: int = 60, seed: int = None,
                       max_copies: int = 4, rng: random.Random = None) -> list:
    rng = rng or random.Random(seed)
    templates = list(pool.values())

    basics = [c for c in templates if isinstance(c, PokemonCard) and c.stage == Stage.BASIC]
    stage1s = [c for c in templates if isinstance(c, PokemonCard) and c.stage == Stage.STAGE_1]
    stage2s = [c for c in templates if isinstance(c, PokemonCard) and c.stage == Stage.STAGE_2]
    energies = [c for c in templates if isinstance(c, EnergyCard) and not getattr(c, "_special", False)]
    trainers = [c for c in templates if isinstance(c, TrainerCard)]

    if not basics or not energies:
        raise ValueError("Card pool must contain at least one Basic Pokemon and one basic Energy.")

    deck_counts: dict = {}

    def add(card, n):
        deck_counts[card.card_id] = deck_counts.get(card.card_id, 0) + n

    # Pick a handful of basic-Pokemon "cores" and try to include their
    # evolution lines so the deck can actually function.
    chosen_basics = rng.sample(basics, k=min(6, len(basics)))
    for b in chosen_basics:
        add(b, min(max_copies, 3))
        evo1 = [c for c in stage1s if c.evolves_from == b.name]
        if evo1:
            e1 = rng.choice(evo1)
            add(e1, min(max_copies, 2))
            evo2 = [c for c in stage2s if c.evolves_from == e1.name]
            if evo2:
                add(rng.choice(evo2), min(max_copies, 2))

    # Fill remaining slots with basic energy + a sprinkling of trainers.
    total = sum(deck_counts.values())
    remaining = size - total
    n_energy = max(10, remaining // 2)
    n_trainer = remaining - n_energy

    energy_pick = rng.sample(energies, k=min(2, len(energies)))
    per_energy = n_energy // max(1, len(energy_pick))
    for e in energy_pick:
        add(e, per_energy)

    trainer_pick = rng.sample(trainers, k=min(n_trainer, len(trainers)))
    for t in trainer_pick:
        add(t, 1)

    # Adjust to hit exact size (trim or pad with basic energy).
    total = sum(deck_counts.values())
    if total < size and energy_pick:
        add(energy_pick[0], size - total)
    elif total > size:
        overflow = total - size
        for cid in list(deck_counts.keys()):
            if overflow <= 0:
                break
            take = min(overflow, deck_counts[cid])
            deck_counts[cid] -= take
            overflow -= take
        deck_counts = {k: v for k, v in deck_counts.items() if v > 0}

    deck = []
    for card_id, count in deck_counts.items():
        template = pool[card_id]
        for _ in range(count):
            deck.append(template.clone())
    rng.shuffle(deck)
    return deck
