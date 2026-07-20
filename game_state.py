"""
GameState: the authoritative, mutable state of one PTCG match, plus the
Player container for one side's zones (deck, hand, discard, prizes,
active, bench).

This module has NO dependency on gymnasium -- it's pure game logic and
can be unit tested / used standalone (e.g. for self-play data generation)
independent of the RL wrapper.
"""

from __future__ import annotations
import random
from .cards import PokemonCard, EnergyCard, TrainerCard, StatusCondition, TrainerSubtype, Stage


class Player:
    def __init__(self, name: str, deck: list):
        self.name = name
        self.deck = deck
        self.hand: list = []
        self.discard: list = []
        self.prizes: list = []
        self.active: PokemonCard | None = None
        self.bench: list[PokemonCard] = []
        self.energy_attached_this_turn = False
        self.supporter_played_this_turn = False
        self.retreated_this_turn = False
        self.gx_used = False  # once per GAME (not per turn), tracked per player

    @property
    def all_in_play(self) -> list:
        return ([self.active] if self.active else []) + self.bench


class GameState:
    BENCH_SIZE = 5
    PRIZE_COUNT = 6
    HAND_SIZE_START = 7
    MAX_TURNS = 200  # safety cap so an env episode can't loop forever

    def __init__(self, deck_a: list, deck_b: list, name_a="Player A", name_b="Player B", seed=None):
        self.rng = random.Random(seed)
        self.players = [Player(name_a, deck_a), Player(name_b, deck_b)]
        self.turn_number = 1
        self.current_player_idx = 0
        self.first_player_idx = 0
        self.winner = None  # None | 0 | 1 | "draw"
        self.deck_out_loser_idx = None
        self.pending_stadium: TrainerCard | None = None
        self.log_lines: list = []
        self._setup()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _setup(self):
        for p in self.players:
            self.rng.shuffle(p.deck)
            p.hand = [p.deck.pop() for _ in range(min(self.HAND_SIZE_START, len(p.deck)))]
            # Mulligan-for-no-basic-Pokemon is a real PTCG rule; simplified
            # here by reshuffling hands lacking a Basic once (documented
            # simplification -- extend if you need full mulligan chains).
            attempts = 0
            while not any(isinstance(c, PokemonCard) and c.stage.value == "Basic" for c in p.hand) and attempts < 5:
                p.deck.extend(p.hand)
                self.rng.shuffle(p.deck)
                p.hand = [p.deck.pop() for _ in range(min(self.HAND_SIZE_START, len(p.deck)))]
                attempts += 1
            p.prizes = [p.deck.pop() for _ in range(min(self.PRIZE_COUNT, len(p.deck)))]

    def setup_initial_board(self, player: Player):
        """Places an opening active (and fills bench with further Basics
        up to BENCH_SIZE) from the player's opening hand. Simplification:
        real PTCG has a simultaneous face-down reveal step; here we just
        auto-place the first Basic(s) drawn, which is strategically
        equivalent for a solo RL agent (no hidden-info advantage lost,
        since bench choice is still open to the agent every later turn)."""
        basics_in_hand = [c for c in player.hand if isinstance(c, PokemonCard) and c.stage == Stage.BASIC]
        if not basics_in_hand:
            return
        active = basics_in_hand[0]
        player.hand.remove(active)
        active.turn_played = self.turn_number
        player.active = active
        for c in basics_in_hand[1:]:
            if len(player.bench) >= self.BENCH_SIZE:
                break
            player.hand.remove(c)
            c.turn_played = self.turn_number
            player.bench.append(c)

    def log(self, msg: str):
        self.log_lines.append(msg)

    # ------------------------------------------------------------------
    # accessors
    # ------------------------------------------------------------------
    @property
    def current_player(self) -> Player:
        return self.players[self.current_player_idx]

    def other_player(self, player: Player) -> Player:
        return self.players[1] if player is self.players[0] else self.players[0]

    def opponent_of_current(self) -> Player:
        return self.other_player(self.current_player)

    # ------------------------------------------------------------------
    # core mutations shared by rules_engine / effects
    # ------------------------------------------------------------------
    def draw_cards(self, player: Player, n: int):
        for _ in range(n):
            if not player.deck:
                # Decking out is a loss condition, resolved by rules_engine
                # at the start-of-turn check; we just stop drawing here.
                return
            player.hand.append(player.deck.pop())

    def start_of_turn_reset(self, player: Player):
        player.energy_attached_this_turn = False
        player.supporter_played_this_turn = False
        player.retreated_this_turn = False
        for mon in player.all_in_play:
            mon.evolved_this_turn = False

    def move_to_discard(self, player: Player, mon: PokemonCard):
        for e in mon.attached_energy:
            player.discard.append(e)
        if mon.attached_tool:
            player.discard.append(mon.attached_tool)
        mon.reset_battle_state()
        player.discard.append(mon)

    def knockout_check(self, player: Player) -> list:
        """Move any knocked-out Pokemon (active or bench) to discard,
        award prizes to the OTHER player. Returns list of KO'd mon names."""
        opponent = self.other_player(player)
        kos = []
        if player.active and player.active.is_knocked_out:
            kos.append(player.active)
        kos.extend([m for m in player.bench if m.is_knocked_out])

        for mon in kos:
            prize_n = min(mon.prize_value, len(opponent.prizes))
            for _ in range(prize_n):
                if opponent.prizes:
                    card = opponent.prizes.pop()
                    opponent.hand.append(card)
            if mon is player.active:
                player.active = None
            else:
                player.bench.remove(mon)
            self.move_to_discard(player, mon)
            self.log(f"{mon.name} was knocked out; {opponent.name} takes {prize_n} prize(s).")

        if player.active is None and player.bench:
            # Rules engine / agent must choose replacement; GameState just
            # flags that a forced-switch decision is pending.
            player.active = None
        return [m.name for m in kos]

    def begin_turn(self, player: Player):
        """Draw phase + per-turn flag reset. Per official rules, the
        player going first does not draw on their very first turn."""
        self.start_of_turn_reset(player)
        is_first_turn_of_game = (self.turn_number == 1 and player is self.players[self.first_player_idx])
        if not is_first_turn_of_game:
            if not player.deck:
                self.deck_out_loser_idx = self.players.index(player)
            else:
                self.draw_cards(player, 1)

    def advance_turn(self):
        self.current_player_idx = 1 - self.current_player_idx
        if self.current_player_idx == self.first_player_idx:
            self.turn_number += 1

    def check_win_conditions(self) -> str | None:
        """Returns 'A', 'B', 'draw', or None.
        A player WINS by taking all of their own prize cards (prizes hits 0).
        A player LOSES if they have no Pokemon in play, or if they deck out
        (must draw with an empty deck) on their turn."""
        a, b = self.players
        a_wins_on_prizes = len(a.prizes) == 0
        b_wins_on_prizes = len(b.prizes) == 0
        a_lost = (a.active is None and not a.bench) or self.deck_out_loser_idx == 0
        b_lost = (b.active is None and not b.bench) or self.deck_out_loser_idx == 1

        if a_wins_on_prizes and b_wins_on_prizes:
            return "draw"
        if a_wins_on_prizes:
            return "A"
        if b_wins_on_prizes:
            return "B"
        if a_lost and b_lost:
            return "draw"
        if a_lost:
            return "B"
        if b_lost:
            return "A"
        if self.turn_number >= self.MAX_TURNS:
            return "draw"
        return None
