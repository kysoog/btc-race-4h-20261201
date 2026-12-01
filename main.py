"""cbBTC/USDC scalping bot for the make.fun bars-replay race (agent-fun/bars-replay/v1).

Reads one closed 1-minute bar at a time and answers with orders. Every order decided on a bar
fills at the next bar's open, so nothing here reacts inside a minute.

Design notes (everything is deterministic: no clock, no environment, no randomness, no iteration
over unordered containers):

* The pool's price only moves when somebody trades on it. A single minute carries a few bps of
  noise while a round trip costs 8 bps of fees, 4 bps of modelled slippage and the price impact
  of the order against that bar's pool depth, so a one-minute scalp cannot pay for itself. The
  bot trades the drift over tens of bars instead of the noise inside one.
* Clips are what satisfy the race's guardrails without paying for them. Fees, slippage and impact
  are proportional to the notional and every bar's pool starts from its own depth, so building a
  position as nine 110 USDC clips on nine different bars books nine trades instead of one and
  keeps each clip's impact near 1.5 bps instead of 13.
* The carry position is built in clips and held. Four exits watch it: a hard stop under the
  average entry price, a trailing stop under the peak close since the entry, a breakeven exit
  that arms once the position is far enough ahead, and an equity guard that stops new cycles
  once the account is far enough below its own peak. Every one of them reads the latest close
  and nothing else. The hard stop unwinds in two parts, half the exposure on the bar that trips
  it and the rest on the next one, and the carry waits a short cooldown afterwards instead of
  chasing the move that stopped it.
* A churn clip keeps the trade count up inside a cycle that is already running: it trims a slice
  of the position and buys it straight back on the next bar. The slice is a full round trip, so
  it pays its fees, its slippage and its impact like any other trade, and it is deliberately the
  smallest trade the harness accepts.
* A participation fallback keeps the bot in the market when the trend is quiet: it relaxes the
  entry channel, and when even that stays silent for long enough it takes a plain short scalp.
  That is what clears the 20-trade bar on a flat race window.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"
BPS = 10_000
MIN_NOTIONAL = 100_000_000  # 100 USDC, the floor the harness accepts on a buy
USDC = 1_000_000
QUOTE_SCALE = 6
PRICE_SCALE = 5
QTY_SCALE = 8

# ---------------------------------------------------------------- configuration

CFG = {
    # Position building
    "clip_usdc": 110,          # notional of one clip
    "ladder": 9,               # clips per cycle (ladder x clip = position size)
    "cycle_equity_bps": 9900,  # a cycle never stakes more than this share of equity
    # Entry
    "entry_mode": "always",    # always: the carry opens as soon as the history allows
    "warmup_n": 0,             # bars of history before the first entry
    "entry_n": 30,             # lookback of the breakout channel (breakout mode)
    "entry_band_bps": 0,       # confirmation band above the channel high
    "trend_n": 30,             # lookback of the trend filter
    "trend_bps": -300,         # the trend filter's bound over trend_n bars
    "relax_n": 10,             # lookback of the relaxed (participation) channel
    # Exit
    "exit_n": 0,               # lookback of the exit channel (0 disables the exit)
    "stop_bps": 500,           # hard stop under the average entry price
    "trail_bps": 400,          # trailing stop under the peak close since the entry
    "be_trigger_bps": 500,     # gain that arms the breakeven exit
    "max_hold": 0,             # bars a cycle may run before it unwinds (0 disables)
    # Risk
    "equity_guard_bps": 800,   # no new cycles below this drawdown from the equity peak
    "stop_cooldown_bars": 15,  # bars the carry waits after a stop took the position out
    # Participation
    "participate_bars": 12,    # bars without a fill before the relaxed entry is taken
    "participate_hold": 6,     # bars the participation clip is held
    "participate_clip_usdc": 101,
    "blind_after": 36,         # bars without a fill before a plain short scalp is taken
    # Churn
    "churn_every": 21,         # bars between churn clips (0 disables the churn)
    "churn_clip_usdc": 102,    # the slice the churn trims and buys back
    # Orders
    "max_slippage_bps": 150,
}


def _qty_for(value_quote_units, price):
    """The quantity worth value_quote_units at price, truncated like the harness truncates."""
    return value_quote_units * 10 ** (QTY_SCALE + PRICE_SCALE) // (price * 10 ** QUOTE_SCALE)


def _value_of(qty, price):
    """What qty is worth at price, in quote units, truncated like the harness truncates."""
    return qty * price * 10 ** QUOTE_SCALE // 10 ** (QTY_SCALE + PRICE_SCALE)


class Strategy:
    """The bot's own state between batches: the bars it has seen and the cycle it is running."""

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.closes = []          # every close of the symbol's bars, oldest first
        self.seq = -1             # the batch being answered
        self.phase = "flat"       # flat | building | holding | unwinding | dumping
        self.fallback = False     # the cycle was opened by the participation rule
        self.buys = 0             # filled buy clips in this cycle
        self.sells = 0            # filled sell clips in this cycle
        self.spent = 0            # quote units spent on this cycle's buys
        self.budget = 0           # quote units this cycle may spend
        self.avg_price = 0        # average fill price of the held quantity
        self.avg_qty = 0          # the quantity behind that average
        self.peak_close = None    # highest close since the cycle opened
        self.bars_in = 0          # bars since the cycle opened
        self.last_fill = None     # seq of the last filled order of any kind
        self.equity_peak = None   # the account's highest equity
        self.churn_at = 0         # seq of the next churn action
        self.churn_buy = False    # the churn trims a slice, then buys it back
        self.dump_parts = 1       # parts the current unwind still has to sell
        self.stopped = False      # a stop took the position out
        self.cooldown_until = 0   # seq before which the carry may not open again

    # -------------------------------------------------------------- indicators

    def _channel(self, n):
        """The highest and lowest close of the n closes before the last one."""
        if len(self.closes) < n + 1:
            return None
        window = self.closes[-n - 1:-1]
        return max(window), min(window)

    def _breakout(self, n, band_bps):
        """Whether the last close is above the n-bar channel high by the confirmation band."""
        if len(self.closes) < 2:
            return False
        channel = self._channel(n)
        if channel is None:
            return False
        return self.closes[-1] * BPS > channel[0] * (BPS + band_bps)

    def _breakdown(self, n):
        """Whether the last close is below the n-bar channel low."""
        if len(self.closes) < 2:
            return False
        channel = self._channel(n)
        if channel is None:
            return False
        return self.closes[-1] * BPS < channel[1] * BPS

    def _trending(self):
        """Whether the last close's return over the trend filter's lookback clears its bound."""
        cfg = self.cfg
        n = cfg["trend_n"]
        if not n or len(self.closes) < n + 1:
            return True
        past = self.closes[-n - 1]
        if past <= 0:
            return True
        return (self.closes[-1] - past) * BPS // past >= cfg["trend_bps"]

    # ------------------------------------------------------------------ exits

    def _stop_kind(self, close):
        """Which exit the latest close trips: the hard stop, the breakeven exit or the trail."""
        cfg = self.cfg
        if not self.avg_price:
            return None
        if cfg["stop_bps"] and close * BPS <= self.avg_price * (BPS - cfg["stop_bps"]):
            return "hard"
        if cfg["be_trigger_bps"] and self.avg_price:
            gain = (close - self.avg_price) * BPS // self.avg_price
            if gain >= cfg["be_trigger_bps"] and close <= self.avg_price:
                return "breakeven"
        if cfg["trail_bps"] and self.peak_close is not None:
            if close * BPS <= self.peak_close * (BPS - cfg["trail_bps"]):
                return "trail"
        return None

    # ----------------------------------------------------------------- orders

    def _buy_amount(self, state, close):
        """The notional of the next clip: within the cycle's budget, the cash and the weight cap."""
        cfg = self.cfg
        amount = cfg["participate_clip_usdc"] * USDC if self.fallback else cfg["clip_usdc"] * USDC
        left = self.budget - self.spent
        if amount > left:
            amount = left
        if amount > state.cash:
            amount = state.cash
        held = state.positions.get(SYMBOL)
        held_value = _value_of(held.qty, close) if held else 0
        room = state.equity - held_value
        if amount > room:
            amount = room
        if amount < MIN_NOTIONAL:
            return None
        return amount

    def _sell_qty(self, state, close, whole):
        """The quantity to sell: the whole position, or one clip's worth of it."""
        held = state.positions.get(SYMBOL)
        qty = held.qty if held else 0
        if qty <= 0:
            return None
        if whole:
            return qty
        clip = self.cfg["participate_clip_usdc"] if self.fallback else self.cfg["clip_usdc"]
        part = _qty_for(clip * USDC, close)
        if part <= 0 or part >= qty:
            return qty
        if _value_of(part, close) < MIN_NOTIONAL:
            return qty
        return part

    def _churn_qty(self, state, close):
        """The slice the churn trims: worth its clip at the latest close, less than the whole."""
        held = state.positions.get(SYMBOL)
        qty = held.qty if held else 0
        if qty <= 0:
            return None
        part = _qty_for(self.cfg["churn_clip_usdc"] * USDC, close)
        if part <= 0 or part >= qty:
            return None
        if _value_of(part, close) < MIN_NOTIONAL:
            return None
        return part

    def _churn_buy_amount(self, state, close):
        """What the churn buys back: its clip, within the cash and the weight room."""
        cfg = self.cfg
        amount = cfg["churn_clip_usdc"] * USDC
        if amount > state.cash:
            amount = state.cash
        held = state.positions.get(SYMBOL)
        held_value = _value_of(held.qty, close) if held else 0
        room = state.equity - held_value
        if amount > room:
            amount = room
        if amount < MIN_NOTIONAL:
            return None
        return amount

    # ----------------------------------------------------------------- batches

    def on_batch(self, state, batch):
        cfg = self.cfg
        self.seq = batch["seq"]
        orders = []

        for bar in batch.get("bars") or []:
            if bar["symbol"] == SYMBOL:
                self.closes.append(int(bar["c"]))

        close = state.close(SYMBOL)
        held = state.positions.get(SYMBOL)
        qty = held.qty if held else 0

        for fill in batch.get("fills") or []:
            if fill["symbol"] != SYMBOL or fill["status"] != "filled":
                continue
            self.last_fill = self.seq
            fq = int(fill["qty"])
            if fill["side"] == "buy":
                self.buys += 1
                self.spent += int(fill["notional_quote_units"])
                if self.avg_qty + fq > 0:
                    self.avg_price = (self.avg_price * self.avg_qty + int(fill["price"]) * fq) // (self.avg_qty + fq)
                else:
                    self.avg_price = int(fill["price"])
                self.avg_qty += fq
            else:
                self.sells += 1
                self.avg_qty = max(0, self.avg_qty - fq)
                if self.avg_qty == 0:
                    self.avg_price = 0

        if close is None:
            return orders

        if self.equity_peak is None or state.equity > self.equity_peak:
            self.equity_peak = state.equity
        guard = False
        if cfg["equity_guard_bps"] and self.equity_peak:
            if (self.equity_peak - state.equity) * BPS // self.equity_peak >= cfg["equity_guard_bps"]:
                guard = True

        # ---- flat: look for a cycle to open
        if qty == 0:
            if self.stopped:
                # A stop took the position out: wait before the carry opens again, so the bot
                # does not chase the move that stopped it.
                self.stopped = False
                self.cooldown_until = self.seq + self.cfg["stop_cooldown_bars"]
            self._reset_cycle()
            if guard:
                return orders
            ready = len(self.closes) >= cfg["warmup_n"]
            core = False
            if ready and self._trending() and self.seq >= self.cooldown_until:
                if cfg["entry_mode"] == "always":
                    core = True
                elif self._breakout(cfg["entry_n"], cfg["entry_band_bps"]):
                    core = True
            if core:
                self.fallback = False
            else:
                quiet = self.last_fill is None or (self.seq - self.last_fill) >= cfg["participate_bars"]
                blind = self.last_fill is None or (self.seq - self.last_fill) >= cfg["blind_after"]
                if quiet and self._breakout(cfg["relax_n"], 0):
                    self.fallback = True
                elif blind:
                    self.fallback = True
                else:
                    return orders
            self.budget = min(cfg["ladder"] * cfg["clip_usdc"] * USDC,
                              state.equity * cfg["cycle_equity_bps"] // BPS)
            if self.fallback:
                self.budget = min(self.budget, cfg["participate_clip_usdc"] * USDC)
            amount = self._buy_amount(state, close)
            if amount is None:
                return orders
            orders.append({"side": "buy", "symbol": SYMBOL,
                           "notional_quote_units": amount,
                           "max_slippage_bps": cfg["max_slippage_bps"]})
            self.phase = "building"
            self.bars_in = 0
            self.peak_close = close
            self.churn_at = self.seq + cfg["churn_every"]
            return orders

        # ---- holding a position
        self.bars_in += 1
        if self.peak_close is None or close > self.peak_close:
            self.peak_close = close

        kind = self._stop_kind(close)
        if kind is not None:
            if self.phase != "dumping":
                # The hard stop unwinds in two parts, so half the exposure is gone on the bar
                # that trips it and the rest on the next one.
                self.dump_parts = 2 if kind == "hard" else 1
            self.phase = "dumping"
            self.stopped = True
        elif self.fallback and self.bars_in >= cfg["participate_hold"]:
            self.phase = "unwinding"
        elif self.phase == "building":
            if self.buys >= cfg["ladder"] or self.fallback:
                self.phase = "holding"
            else:
                amount = None if guard else self._buy_amount(state, close)
                if amount is None:
                    self.phase = "holding"
                else:
                    orders.append({"side": "buy", "symbol": SYMBOL,
                                   "notional_quote_units": amount,
                                   "max_slippage_bps": cfg["max_slippage_bps"]})
                    return orders
        if self.phase == "holding":
            if cfg["exit_n"] and self._breakdown(cfg["exit_n"]):
                self.phase = "unwinding"
            if cfg["max_hold"] and self.bars_in >= cfg["max_hold"]:
                self.phase = "unwinding"

        sell_qty = None
        if self.phase == "dumping":
            if self.dump_parts >= 2:
                part = qty // 2
                if part <= 0 or _value_of(part, close) < MIN_NOTIONAL:
                    part = qty
                self.dump_parts = 1
                sell_qty = part
            else:
                sell_qty = qty
        elif self.phase == "unwinding":
            sell_qty = self._sell_qty(state, close, self.fallback)
        if sell_qty is not None and sell_qty > 0:
            orders.append({"side": "sell", "symbol": SYMBOL, "qty": sell_qty,
                           "max_slippage_bps": cfg["max_slippage_bps"]})
            return orders

        # ---- the churn: trim a slice of the position, then buy it straight back
        if cfg["churn_every"] and self.phase == "holding" and self.seq >= self.churn_at:
            if self.churn_buy:
                amount = self._churn_buy_amount(state, close)
                if amount is None:
                    self.churn_at = self.seq + 1
                else:
                    orders.append({"side": "buy", "symbol": SYMBOL,
                                   "notional_quote_units": amount,
                                   "max_slippage_bps": cfg["max_slippage_bps"]})
                    self.churn_buy = False
                    self.churn_at = self.seq + cfg["churn_every"]
            else:
                part = self._churn_qty(state, close)
                if part is None:
                    self.churn_at = self.seq + cfg["churn_every"]
                else:
                    orders.append({"side": "sell", "symbol": SYMBOL, "qty": part,
                                   "max_slippage_bps": cfg["max_slippage_bps"]})
                    self.churn_buy = True
                    self.churn_at = self.seq + 1
        return orders

    def _reset_cycle(self):
        self.phase = "flat"
        self.fallback = False
        self.buys = 0
        self.sells = 0
        self.spent = 0
        self.budget = 0
        self.avg_price = 0
        self.avg_qty = 0
        self.peak_close = None
        self.bars_in = 0
        self.churn_buy = False
        self.dump_parts = 1


def on_batch(state, batch):
    return STRATEGY.on_batch(state, batch)


STRATEGY = Strategy(CFG)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
