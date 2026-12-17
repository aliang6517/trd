"""main.tick: concurrent strategies, per-strategy exits, kill flatten of ALL positions."""
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import main
from core.models import Bar, OpenPosition, Order


def _bar(price="500"):
    p = Decimal(price)
    return Bar("SPY", p, p, p, p, 1000, datetime.now(timezone.utc))


def _pos(strategy, direction="long"):
    return OpenPosition("SPY", direction, Decimal("10"), Decimal("500"), Decimal("490"),
                        Decimal("510"), datetime.now(timezone.utc), strategy, strategy)


def _order(side="SELL"):
    return Order("o", "SPY", side, "MARKET", Decimal("10"), None, "FILLED",
                 datetime.now(timezone.utc), fill_price=Decimal("500"))


def test_kill_flattens_all_positions(monkeypatch):
    st = main.state
    monkeypatch.setattr(st, "killed", True)
    monkeypatch.setattr(st, "open_positions", {"a": _pos("a"), "b": _pos("b", "short")})
    data, exe, port = MagicMock(), MagicMock(), MagicMock()
    data.fetch.return_value = [_bar()]
    exe.execute_exit.return_value = _order()
    main.tick(data, [], MagicMock(), exe, port)
    assert exe.execute_exit.call_count == 2
    assert {c.args[1].strategy for c in port.on_exit.call_args_list} == {"a", "b"}


def test_every_strategy_sees_bar_and_only_exiting_one_closes(monkeypatch):
    st = main.state
    monkeypatch.setattr(st, "killed", False)
    pa, pb = _pos("a"), _pos("b")
    monkeypatch.setattr(st, "open_positions", {"a": pa, "b": pb})
    sa, sb, sc = MagicMock(), MagicMock(), MagicMock()
    sa.name, sb.name, sc.name = "a", "b", "c"
    sa.check_exit.return_value = "take_profit"
    sb.check_exit.return_value = None
    for s in (sa, sb, sc):
        s.on_bars.return_value = None
    data, exe, port, risk = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    data.fetch.return_value = [_bar()]
    exe.execute_exit.return_value = _order()
    main.tick(data, [sa, sb, sc], risk, exe, port)
    exe.execute_exit.assert_called_once()
    assert exe.execute_exit.call_args.args[0] is pa
    # on_bars gets each strategy's own position (or None) - a's was cleared only
    # by portfolio.on_exit (mocked), so it still shows here
    assert sb.on_bars.call_args.args[1] is pb
    assert sc.on_bars.call_args.args[1] is None
