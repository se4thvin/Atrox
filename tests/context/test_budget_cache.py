"""The context budget, usage calibration and the prompt-cache monitor."""

import pytest
from context_fixtures import make_bench

from atrox.context import (
    CACHE_BREAK,
    PROMPT_SHRANK,
    REFERENCE_HISTORY_TOKENS,
    CacheMonitor,
    ContextBudget,
    UsageCalibration,
    default_summary_tokens,
)
from atrox.core import ContextConfig
from atrox.events import CompactionCompleted, ContextMaskApplied, WarningEvent

# --- budget -------------------------------------------------------------------------


def test_the_default_budget_is_the_split_of_the_design() -> None:
    budget = ContextBudget.from_config(ContextConfig(), prefix_tokens=5_000)

    assert budget.window_tokens == 49_152
    assert (budget.prefix_tokens, budget.output_reserve, budget.slack_tokens) == (
        5_000,
        6_000,
        3_000,
    )
    assert budget.history_tokens == 49_152 - 5_000 - 6_000 - 3_000
    assert (
        budget.prefix_tokens + budget.output_reserve + budget.slack_tokens + budget.history_tokens
        == budget.window_tokens
    )
    # 50 % and 80 % of the history budget.
    assert budget.mask_at == budget.history_tokens // 2
    assert budget.compact_at == budget.history_tokens * 8 // 10
    # A compacted history may use half of it.
    assert budget.compact_target == budget.history_tokens // 2
    assert budget.prompt_limit == 49_152 - 6_000
    # At or above the reference budget the configured sizes apply unscaled.
    assert budget.history_tokens >= REFERENCE_HISTORY_TOKENS
    assert budget.keep_recent_tokens == 6_000
    # Masking must free 18 % of the history budget, or 5K if that is more.
    assert budget.mask_min_freed == budget.history_tokens * 18 // 100 > 5_000
    # The summary size is derived from the window: 49K / 16, within half the reserve.
    assert (budget.user_messages_tokens, budget.summary_tokens) == (4_000, 3_000)
    assert budget.request_limit == budget.history_tokens + 3_000
    # 2 % of the window is kept free on every request.
    assert budget.prompt_margin == 49_152 * 2 // 100


def test_a_smaller_window_scales_the_sizes_but_not_the_summary() -> None:
    config = ContextConfig(window_tokens=32_768)
    budget = ContextBudget.from_config(config, prefix_tokens=2_200)

    history = 32_768 - 2_200 - 6_000 - 3_000
    assert budget.history_tokens == history
    # 18 % of this budget is more than the scaled 5K.
    assert budget.mask_min_freed == history * 18 // 100
    assert budget.mask_min_freed > 5_000 * history // REFERENCE_HISTORY_TOKENS
    assert budget.keep_recent_tokens == 6_000 * history // REFERENCE_HISTORY_TOKENS
    assert budget.user_messages_tokens == 4_000 * history // REFERENCE_HISTORY_TOKENS
    # Not scaled with the history: derived from the window (32K / 16).
    assert budget.summary_tokens == 2_000
    configured = ContextBudget.from_config(
        config.model_copy(update={"summary_max_tokens": 1_500}), prefix_tokens=2_200
    )
    assert configured.summary_tokens == 1_500
    # What a compaction keeps stays well below the mask threshold, so the next
    # threshold is not reached at once.
    kept = budget.keep_recent_tokens + budget.user_messages_tokens + budget.summary_tokens
    assert kept < budget.mask_at


def test_the_budget_can_be_built_from_the_history_budget_the_engine_passes() -> None:
    config = ContextConfig(window_tokens=32_768)
    direct = ContextBudget.from_config(config, prefix_tokens=2_200)

    assert ContextBudget.for_history(config, direct.history_tokens) == direct


def test_a_prefix_that_fills_the_window_leaves_no_history_and_nothing_is_due() -> None:
    budget = ContextBudget.from_config(ContextConfig(window_tokens=10_000), prefix_tokens=9_000)

    assert budget.history_tokens == 0
    # The limit is what is really left, not the slack.
    assert budget.request_limit == 0
    tight = ContextBudget.from_config(ContextConfig(window_tokens=12_000), prefix_tokens=5_000)
    assert (tight.history_tokens, tight.request_limit) == (0, 1_000)
    assert not budget.mask_due(5_000)
    assert not budget.compaction_due(5_000)


@pytest.mark.parametrize(
    ("tokens", "mask", "compact"),
    [(4_999, False, False), (5_000, True, False), (7_999, True, False), (8_000, True, True)],
)
def test_thresholds_are_inclusive(tokens: int, mask: bool, compact: bool) -> None:
    budget = ContextBudget.for_history(ContextConfig(), 10_000)

    assert (budget.mask_due(tokens), budget.compaction_due(tokens)) == (mask, compact)


def test_fractions_are_rounded_not_truncated() -> None:
    # 0.57 * 10_000 is 5699.999... as a float.
    config = ContextConfig(mask_threshold=0.57, compact_threshold=0.83, compact_target=0.29)
    budget = ContextBudget.for_history(config, 10_000)

    assert (budget.mask_at, budget.compact_at, budget.compact_target) == (5_700, 8_300, 2_900)


def test_the_compaction_target_must_be_below_the_threshold() -> None:
    with pytest.raises(ValueError, match="compact_target"):
        ContextConfig(compact_target=0.8)


def test_slack_must_leave_room_in_the_window() -> None:
    with pytest.raises(ValueError, match="slack_tokens"):
        ContextConfig(window_tokens=8_000, output_reserve=6_000, slack_tokens=2_000)


# --- calibration --------------------------------------------------------------------


def test_estimates_pass_through_until_the_server_reports_usage() -> None:
    calibration = UsageCalibration()

    assert not calibration.calibrated
    assert calibration.adjust(1_000) == 1_000
    calibration.observe(1_000, None)
    calibration.observe(0, 500)
    assert not calibration.calibrated


def test_estimates_are_scaled_by_the_largest_recent_ratio() -> None:
    calibration = UsageCalibration(window=3)
    calibration.observe(10_000, 15_000)

    assert calibration.calibrated
    assert calibration.ratio == (15_000, 10_000)
    assert calibration.adjust(4_000) == 6_000
    assert calibration.adjust(1) == 2  # rounded up
    # A smaller ratio later does not lower the scale while the larger one is recent.
    calibration.observe(10_000, 8_000)
    assert calibration.ratio == (15_000, 10_000)
    calibration.observe(10_000, 9_000)
    assert calibration.adjust(4_000) == 6_000
    # Once it is older than the window, the largest of the recent ones applies;
    # a ratio below one is used too.
    calibration.observe(10_000, 8_500)
    assert calibration.ratio == (9_000, 10_000)
    assert calibration.adjust(4_000) == 3_600


def test_the_recorded_underestimate_is_covered_by_the_window_and_the_margin() -> None:
    # The long-horizon run of issue #81: the latest ratio said 43.2K, the server
    # counted 47.6K. Larger ratios had been seen a few requests before.
    calibration = UsageCalibration()
    for estimated, reported in ((29_403, 32_923), (31_000, 34_100), (38_856, 42_090)):
        calibration.observe(estimated, reported)
    budget = ContextBudget.from_config(ContextConfig(), prefix_tokens=3_170)

    # 32_923 / 29_403 is the largest ratio, about 1.12.
    assert calibration.ratio == (32_923, 29_403)
    assert not budget.fits(calibration.adjust(40_000))
    assert budget.fits(calibration.adjust(35_000))


def test_an_implausible_ratio_is_clamped() -> None:
    calibration = UsageCalibration(window=1)

    calibration.observe(1_000, 100_000)
    assert calibration.adjust(100) == 400
    calibration.observe(100_000, 10)
    assert calibration.adjust(100) == 50


# --- what may be sent ---------------------------------------------------------------


def test_a_request_fits_only_with_its_output_limit_and_the_margin() -> None:
    budget = ContextBudget.from_config(ContextConfig(), prefix_tokens=3_000)
    margin = budget.prompt_margin

    # A loop request may use the whole output reserve.
    assert budget.fits(budget.prompt_limit - margin)
    assert not budget.fits(budget.prompt_limit - margin + 1)
    # A request with a smaller output limit (the summary, the handoff) may be longer,
    # but never so long that prompt, margin and output exceed the window.
    assert budget.fits(49_152 - margin - 700, max_output_tokens=700)
    assert not budget.fits(49_152 - margin - 699, max_output_tokens=700)


def test_the_margin_is_never_below_its_floor() -> None:
    small = ContextBudget.from_config(
        ContextConfig(window_tokens=8_000, output_reserve=2_000, slack_tokens=500),
        prefix_tokens=500,
    )
    off = ContextBudget.from_config(ContextConfig(prompt_margin_fraction=0), prefix_tokens=500)

    assert small.prompt_margin == 256
    assert off.prompt_margin == 256


@pytest.mark.parametrize(
    ("window", "reserve", "expected"),
    [
        (49_152, 6_000, 3_000),
        (32_768, 4_096, 2_000),
        (32_768, 6_000, 2_000),
        (16_384, 6_000, 1_000),
        (8_192, 1_000, 1_000),
        (200_000, 32_000, 4_000),
        (1_000_000, 64_000, 4_000),
        (131_072, 6_000, 3_000),
    ],
)
def test_the_default_summary_size_follows_window_and_reserve(
    window: int, reserve: int, expected: int
) -> None:
    assert default_summary_tokens(window, reserve) == expected


# --- cache monitor ------------------------------------------------------------------


def test_an_append_only_session_has_no_findings() -> None:
    monitor = CacheMonitor()

    assert monitor.observe(5_000, 0) is None  # first request: nothing to compare with
    assert monitor.observe(6_000, 5_000) is None
    assert monitor.observe(7_500, 6_100) is None

    stats = monitor.stats
    assert (stats.requests, stats.unreported_requests) == (3, 0)
    assert (stats.prompt_tokens, stats.cached_tokens) == (18_500, 11_100)
    assert stats.processed_tokens == 7_400
    assert (stats.unexpected_breaks, stats.expected_breaks) == (0, 0)
    last = monitor.last
    assert last is not None
    assert (last.processed_tokens, last.previous_prompt_tokens) == (1_400, 6_000)


def test_a_reread_without_a_rewrite_is_an_unexpected_break() -> None:
    monitor = CacheMonitor()
    monitor.observe(20_000, 0)

    finding = monitor.observe(21_000, 2_000)

    assert finding is not None
    assert finding.code == CACHE_BREAK
    assert "2000 of the 20000" in finding.message
    assert finding.details() == {
        "prompt_tokens": 21_000,
        "cached_tokens": 2_000,
        "processed_tokens": 19_000,
        "previous_prompt_tokens": 20_000,
    }
    assert monitor.stats.unexpected_breaks == 1


def test_a_break_after_masking_or_compaction_is_expected() -> None:
    monitor = CacheMonitor()
    monitor.observe(20_000, 0)
    monitor.history_rewritten()

    assert monitor.observe(9_000, 2_000) is None
    assert (monitor.stats.unexpected_breaks, monitor.stats.expected_breaks) == (0, 1)
    # Only the one request after the rewrite is excused.
    finding = monitor.observe(10_000, 2_000)
    assert finding is not None
    assert finding.code == CACHE_BREAK


def test_a_server_that_reports_no_cached_tokens_is_counted_not_judged() -> None:
    # LM Studio: prompt tokens, but no cached tokens.
    monitor = CacheMonitor()

    assert monitor.observe(5_000, None) is None
    assert monitor.observe(6_000, None) is None

    stats = monitor.stats
    assert (stats.requests, stats.unreported_requests, stats.unexpected_breaks) == (2, 2, 0)
    assert (stats.prompt_tokens, stats.cached_tokens) == (0, 0)
    last = monitor.last
    assert last is not None
    assert last.processed_tokens is None


def test_a_prompt_that_shrinks_on_its_own_means_the_server_truncated() -> None:
    monitor = CacheMonitor()
    monitor.observe(30_000, None)

    assert monitor.observe(27_000, None) is None  # within tolerance (template effects)
    finding = monitor.observe(16_000, None)

    assert finding is not None
    assert finding.code == PROMPT_SHRANK
    assert monitor.stats.unexpected_breaks == 0


def test_a_request_without_usage_keeps_the_expectation() -> None:
    monitor = CacheMonitor()
    monitor.observe(20_000, 0)
    monitor.history_rewritten()

    assert monitor.observe(None, None) is None  # failed request
    assert monitor.observe(9_000, 1_000) is None  # still the first one after the rewrite


def test_percentages_are_checked() -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        CacheMonitor(min_reuse_percent=101)


# --- the manager reads the figures from the bus -------------------------------------


def test_the_manager_warns_about_an_unexpected_cache_break() -> None:
    bench = make_bench()
    bench.report(estimated=10_000, reported=20_000, cached=0)
    bench.report(estimated=10_500, reported=21_000, cached=1_500)

    bench.manager.poll()

    (warning,) = bench.of(WarningEvent)
    assert warning.code == CACHE_BREAK
    assert warning.details["cached_tokens"] == 1_500
    assert warning.details["previous_prompt_tokens"] == 20_000
    assert bench.manager.cache.stats.unexpected_breaks == 1
    # The same reports calibrate the token estimates: the server counts double.
    assert bench.manager.used_tokens(1_000) == 2_000


def test_the_manager_expects_a_break_after_mask_and_compaction_events() -> None:
    bench = make_bench()
    bench.report(estimated=10_000, reported=20_000, cached=0)
    bench.bus.publish(
        ContextMaskApplied(masked_results=4, tokens_before=10_000, tokens_after=6_000)
    )
    bench.report(estimated=6_000, reported=12_000, cached=2_000)
    bench.bus.publish(
        CompactionCompleted(
            tokens_before=6_000, tokens_after=3_000, summary_tokens=500, duration_ms=1
        )
    )
    bench.report(estimated=3_000, reported=6_000, cached=2_000)
    bench.report(estimated=3_500, reported=7_000, cached=6_000)

    bench.manager.poll()

    assert bench.of(WarningEvent) == []
    assert bench.manager.cache.stats.expected_breaks == 2


def test_a_handoff_request_is_not_compared_with_the_turn_requests() -> None:
    # Issue #118: the handoff request before a compaction asks for no tool call, and
    # LM Studio then leaves the tool definitions out of the prompt: 1921 prompt
    # tokens after 4255 for the turn's request, read as a truncation.
    bench = make_bench()
    bench.report(estimated=1_000, reported=4_255)
    bench.report(estimated=1_000, reported=1_921, purpose="handoff")
    bench.report(estimated=1_100, reported=4_647)

    bench.manager.poll()

    assert bench.of(WarningEvent) == []
    assert bench.manager.cache.stats.requests == 2
    # Nor does it skew the calibration of the turn's estimates.
    turns_only = make_bench()
    turns_only.report(estimated=1_000, reported=4_255)
    turns_only.report(estimated=1_100, reported=4_647)
    turns_only.manager.poll()
    assert bench.manager.used_tokens(1_000) == turns_only.manager.used_tokens(1_000)


def test_failed_and_cancelled_requests_are_not_counted() -> None:
    bench = make_bench()
    bench.report(estimated=10_000, reported=None, finish="error")
    bench.report(estimated=10_000, reported=None, finish="cancelled")

    bench.manager.poll()

    assert bench.manager.cache.stats.requests == 0
    assert not bench.manager.calibration.calibrated


def test_closing_the_manager_stops_it_reading_events() -> None:
    bench = make_bench()
    bench.manager.close()
    bench.manager.close()
    bench.report(estimated=10_000, reported=20_000, cached=0)

    bench.manager.poll()

    assert bench.manager.cache.stats.requests == 0
