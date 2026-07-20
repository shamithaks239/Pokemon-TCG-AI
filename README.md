# Pokémon TCG Gymnasium Environment

A full-rules Pokémon TCG engine (OOP, zero dependencies) wrapped in a
Gymnasium environment for DQN, built from your `EN_Card_Data.csv` (1,267
cards converted).

## Setup

```bash
pip install gymnasium numpy torch   # torch only needed for train_dqn.py
```

## Quick start (no dependencies needed)

Verify everything works with your dataset before installing anything else:

```bash
python3 demo_random_play.py ptcg_cards.json 20
```

This plays 20 full games with the built-in heuristic bot on both sides
and prints results — a good smoke test for your machine.

## Train a DQN agent

```bash
python3 train_dqn.py --episodes 2000
```

## File map

| File | Purpose |
|---|---|
| `cards.py` | Card class hierarchy: `PokemonCard`, `EnergyCard`, `TrainerCard`, `Attack`, `Ability` |
| `game_state.py` | `GameState` + `Player`: zones, turn lifecycle, draw phase, knockouts, win conditions |
| `rules_engine.py` | `Action` vocabulary, legal-action enumeration, action resolution, damage calc |
| `effects.py` | Pluggable registry mapping `effect_key` strings to Python functions (Trainer/attack effects) |
| `opponent.py` | Simple heuristic bot (no lookahead) — your training opponent |
| `data_loader.py` | Loads a card-pool JSON/CSV into `Card` objects |
| `convert_dataset.py` | One-off converter: your raw `EN_Card_Data.csv` → `ptcg_cards.json` |
| `deck_builder.py` | Builds a random legal 60-card deck from the card pool |
| `action_codec.py` | Maps engine `Action` objects ↔ fixed `Discrete(N)` gym indices |
| `observation.py` | Encodes `GameState` → fixed-size float vector for the neural net |
| `ptcg_gym_env.py` | The Gymnasium `Env` itself (`PTCGEnv`) |
| `train_dqn.py` | Minimal hand-written DQN with action masking (PyTorch) |
| `demo_random_play.py` | Dependency-free sanity check (engine only, no gym/torch) |
| `ptcg_cards.json` | Your converted dataset, ready to load |

## How the pieces fit together

```
EN_Card_Data.csv --convert_dataset.py--> ptcg_cards.json
                                              |
                                     data_loader.load_card_pool()
                                              |
                                    deck_builder.random_legal_deck()
                                              |
                                       GameState (game_state.py)
                                              |
                          rules_engine.get_legal_actions() / apply_action()
                                              |
                         PTCGEnv (ptcg_gym_env.py) <-- action_codec, observation
                                              |
                                    train_dqn.py (your DQN agent)
```

## Design decisions worth knowing about

- **Action space.** True PTCG legal actions vary every turn (which bench
  slot, which attack, ...). Rather than a giant mostly-illegal
  `Discrete`, the env exposes `info["action_mask"]` each step — a
  boolean array over a fixed `Discrete(415)` space. Your training loop
  must mask illegal actions before argmax/epsilon-greedy (see
  `train_dqn.py`'s `masked_argmax`). This is the standard pattern for
  card/board games (used in AlphaZero-style engines).
- **Observation.** Full public board state (both sides' Pokémon, energy,
  damage, status) plus *your own* hand, aggregated by category
  (basic/stage1/stage2 counts, energy-by-type counts, trainer-subtype
  counts) rather than one-hot per card — with 1,267 distinct cards,
  full one-hot is impractical for an MVP. The opponent's hand/deck are
  represented only by size, preserving hidden information.
- **One `step()` = one decision, not one turn.** A PTCG turn is several
  sequential choices (attach energy → play a trainer → attack). The
  turn only passes to the opponent when you choose `END_TURN` or
  `ATTACK`.
- **Reward shaping.** Small reward for damage dealt, ±1 per prize
  taken/lost, ±10 on win/loss. Tune in `ptcg_gym_env.py` `step()`.
- **Trainer/attack effect text.** `convert_dataset.py` pulled every
  card's raw effect text into `_effect_text` fields in the JSON, but
  left `effect_key: null` — mapping ~900 unique effect texts to code is
  a content-authoring task, not an RL problem. `effects.py` has a
  pluggable registry with several working examples (draw, heal,
  search, switch); extend it as you prioritize which cards your deck
  actually needs. Any card without a mapped `effect_key` just no-ops
  safely (logged, not crashed) — so your dataset is fully usable today,
  with strategic depth increasing as you fill in effects.
- **Symbol mapping simplifications:** `{A}` (ACE SPEC wildcard-type
  energy) and `{Team Rocket}` energy are mapped to Colorless for cost
  purposes — their real "provides any type" / restricted-attachment
  text isn't encoded. Flagged in `convert_dataset.py`'s docstring.
- **Variable damage** (`"30×"` in your CSV, e.g. "60 damage per heads")
  is stored as the base number with `_variable_damage: true`; the
  actual scaling logic lives in each attack's free-text effect and
  needs an `effect_key` to compute correctly — currently it just deals
  the base amount.
- **Deck construction** (`deck_builder.py`) builds *a* legal-ish deck
  (has basics, tries to include evolution lines) but doesn't enforce
  the official 4-copy-max / exactly-60-cards rules strictly — both are
  simple additions once you're building real decks rather than
  smoke-testing.

## Suggested next steps

1. Fill in `effect_key`s in `ptcg_cards.json` for the ~20-30 cards in
   whatever decks you actually want to train with (leave the rest
   `null` — they'll just no-op).
2. Replace `random_legal_deck` with a fixed, curated decklist once you
   have one you like — pass `deck_lists=[decklist_a, decklist_b]` to
   `PTCGEnv`.
3. Once your agent consistently beats the heuristic bot, swap in
   self-play (load your trained network as `opponent_policy=`) for a
   stronger training signal.
4. If training is slow, the biggest win is usually a smarter opponent
   before a smarter network — a bot with 1-ply lookahead will make
   your agent's learning signal much less noisy.
