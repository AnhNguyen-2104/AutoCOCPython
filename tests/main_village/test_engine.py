from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import pytest

from autococ.config.models import MainVillageSettings
from autococ.events import BotEvent, EventBus
from autococ.main_village.engine import MainVillageEngine, SafetyStop
from autococ.main_village.models import (
    MainObservation,
    MainScene,
    OpponentResources,
    ResultResources,
    SceneObservation,
    Viewport,
)


@dataclass
class FakeToken:
    stop_at_checkpoint: int | None = None
    checkpoints: int = 0
    waits: list[float] = field(default_factory=list)

    def checkpoint(self) -> None:
        self.checkpoints += 1
        if self.stop_at_checkpoint == self.checkpoints:
            raise RuntimeError("stopped")

    def wait(self, seconds: float) -> None:
        self.checkpoint()
        self.waits.append(seconds)


@dataclass
class FakePort:
    observations: deque[MainObservation]
    find_results: deque[bool] = field(default_factory=deque)
    result_resources: deque[ResultResources] = field(default_factory=deque)
    deploy_error: Exception | None = None
    confirmed: bool | None = None
    calls: list[str] = field(default_factory=list)

    def scene_is_confirmed(self, candidate: MainObservation) -> bool:
        if self.confirmed is not None:
            return self.confirmed
        return candidate.scene_confidence >= 0.85

    def wait_for_scene(
        self,
        token: FakeToken,
        expected: MainScene,
        *,
        timeout_s: float,
    ) -> MainObservation:
        self.calls.append(f"wait:{expected.value}:{timeout_s}")
        return self.observations.popleft()

    def observe(self, token: FakeToken) -> MainObservation:
        self.calls.append("observe")
        return self.observations.popleft()

    def wait_for_scene_departure(
        self,
        token: FakeToken,
        scene: MainScene,
        *,
        timeout_s: float,
    ) -> MainObservation:
        self.calls.append(f"wait_departure:{scene.value}:{timeout_s}")
        return self.observations.popleft()

    def wait_for_any_scene(
        self,
        token: FakeToken,
        expected: frozenset[MainScene],
        *,
        timeout_s: float,
    ) -> MainObservation:
        scenes = ",".join(scene.value for scene in sorted(expected, key=str))
        self.calls.append(f"wait_any:{scenes}:{timeout_s}")
        return self.observations.popleft()

    def open_attack(self, token: FakeToken) -> None:
        self.calls.append("open_attack")

    def find_match(self, token: FakeToken) -> bool:
        self.calls.append("find_match")
        return self.find_results.popleft()

    def confirm_army_attack(self, token: FakeToken) -> None:
        self.calls.append("confirm_army_attack")

    def skip_opponent(self, token: FakeToken) -> None:
        self.calls.append("skip_opponent")

    def deploy(self, token: FakeToken) -> None:
        self.calls.append("deploy")
        if self.deploy_error is not None:
            raise self.deploy_error

    def read_result_resources(self, token: FakeToken) -> ResultResources:
        self.calls.append("read_result_resources")
        if self.result_resources:
            return self.result_resources.popleft()
        return ResultResources.unreadable()

    def return_home(self, token: FakeToken) -> None:
        self.calls.append("return_home")


def observation(
    scene: MainScene,
    *,
    confidence: float = 0.95,
    gold: int | None = None,
    elixir: int | None = None,
    dark_elixir: int | None = None,
) -> MainObservation:
    return MainObservation(
        scene_observation=SceneObservation(scene, confidence),
        resources=OpponentResources(gold, elixir, dark_elixir, confidence),
        viewport=Viewport(1600, 900),
    )


def accepted_opponent() -> MainObservation:
    return observation(
        MainScene.OPPONENT,
        gold=500_000,
        elixir=500_000,
        dark_elixir=100,
    )


def rejected_opponent() -> MainObservation:
    return observation(
        MainScene.OPPONENT,
        gold=499_999,
        elixir=500_000,
        dark_elixir=100,
    )


def engine(
    port: FakePort,
    events: EventBus,
    **kwargs: object,
) -> MainVillageEngine:
    return MainVillageEngine(port, MainVillageSettings(), events, **kwargs)


def phases(events: EventBus) -> list[str]:
    return [event.details["phase"] for event in events.drain()]


def event_for_phase(events: list[BotEvent], phase: str) -> BotEvent:
    return next(event for event in events if event.details["phase"] == phase)


def completed_battle_observations(count: int) -> deque[MainObservation]:
    observations = [observation(MainScene.HOME)]
    observations.extend(
        observation(scene) if scene is not MainScene.OPPONENT else accepted_opponent()
        for _ in range(count)
        for scene in (
            MainScene.MATCH_MENU,
            MainScene.OPPONENT,
            MainScene.RESULT,
            MainScene.HOME,
        )
    )
    return deque(observations)


def test_reads_confirmed_result_resources_before_returning_home() -> None:
    port = FakePort(
        completed_battle_observations(1),
        deque([True]),
        deque([ResultResources(100, 200, 3, confidence=0.85)]),
    )
    events = EventBus()

    engine(port, events, max_battles=1).run(FakeToken())

    result_index = port.calls.index("wait:result:240.0")
    assert port.calls[result_index + 1 : result_index + 3] == [
        "read_result_resources",
        "return_home",
    ]
    published = events.drain()
    assert event_for_phase(published, "run_started").details == {
        "phase": "run_started",
        "one_battle": True,
    }
    assert event_for_phase(published, "session_loot_updated").details == {
        "phase": "session_loot_updated",
        "gold": 100,
        "elixir": 200,
        "dark_elixir": 3,
        "completed_battles": 1,
    }


def test_accumulates_readable_result_loot_for_a_run() -> None:
    port = FakePort(
        completed_battle_observations(2),
        deque([True, True]),
        deque(
            [
                ResultResources(100, 200, 3, confidence=0.90),
                ResultResources(50, 25, 1, confidence=0.90),
            ]
        ),
    )
    events = EventBus()

    engine(port, events, continuous=True, max_battles=2).run(FakeToken())

    totals = [
        event.details
        for event in events.drain()
        if event.details["phase"] == "session_loot_updated"
    ]
    assert totals == [
        {
            "phase": "session_loot_updated",
            "gold": 100,
            "elixir": 200,
            "dark_elixir": 3,
            "completed_battles": 1,
        },
        {
            "phase": "session_loot_updated",
            "gold": 150,
            "elixir": 225,
            "dark_elixir": 4,
            "completed_battles": 2,
        },
    ]


def test_unreadable_result_loot_does_not_change_the_session_total() -> None:
    port = FakePort(
        completed_battle_observations(1),
        deque([True]),
        deque([ResultResources.unreadable(confidence=0.84)]),
    )
    events = EventBus()

    engine(port, events, max_battles=1).run(FakeToken())

    published = events.drain()
    assert [event.details["phase"] for event in published].count("session_loot_updated") == 0
    assert event_for_phase(published, "result_loot_unreadable").details == {
        "phase": "result_loot_unreadable"
    }


def test_each_run_starts_with_a_fresh_session_loot_total() -> None:
    observations = list(completed_battle_observations(1))
    observations.extend(completed_battle_observations(1))
    port = FakePort(
        deque(observations),
        deque([True, True]),
        deque(
            [
                ResultResources(100, 200, 3, confidence=0.90),
                ResultResources(50, 25, 1, confidence=0.90),
            ]
        ),
    )
    events = EventBus()
    subject = engine(port, events, max_battles=1)

    subject.run(FakeToken())
    subject.run(FakeToken())

    totals = [
        event.details
        for event in events.drain()
        if event.details["phase"] == "session_loot_updated"
    ]
    assert totals == [
        {
            "phase": "session_loot_updated",
            "gold": 100,
            "elixir": 200,
            "dark_elixir": 3,
            "completed_battles": 1,
        },
        {
            "phase": "session_loot_updated",
            "gold": 50,
            "elixir": 25,
            "dark_elixir": 1,
            "completed_battles": 1,
        },
    ]


def test_continuous_mode_starts_the_next_home_match_cycle_until_cancelled() -> None:
    observations = completed_battle_observations(1)
    observations.append(observation(MainScene.MATCH_MENU))
    port = FakePort(
        observations,
        deque([True, True]),
        deque([ResultResources(100, 200, 3, confidence=0.90)]),
    )

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, EventBus(), continuous=True).run(FakeToken(stop_at_checkpoint=12))

    assert port.calls.count("open_attack") == 2
    assert port.calls[-1] == "open_attack"


def test_legacy_direct_opponent_is_reused_without_a_second_capture() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )
    events = EventBus()

    engine(port, events).run(FakeToken())

    assert port.calls == [
        "wait:home:30.0",
        "open_attack",
        "wait:match_menu:30.0",
        "find_match",
        "wait_any:army_review,opponent:45.0",
        "deploy",
        "wait:result:240.0",
        "read_result_resources",
        "return_home",
        "wait:home:30.0",
    ]
    assert phases(events) == [
        "run_started",
        "home_verified",
        "matchmaking",
        "opponent_accepted",
        "deployment_started",
        "battle_wait",
        "result_loot_unreadable",
        "returned_home",
    ]


def test_accepted_opponent_event_explains_resources_and_deployment() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )
    events = EventBus()
    settings = MainVillageSettings()

    MainVillageEngine(port, settings, events).run(FakeToken())

    published = events.drain()
    accepted = event_for_phase(published, "opponent_accepted")
    deployment = event_for_phase(published, "deployment_started")
    assert [event.details["phase"] for event in published] == [
        "run_started",
        "home_verified",
        "matchmaking",
        "opponent_accepted",
        "deployment_started",
        "battle_wait",
        "result_loot_unreadable",
        "returned_home",
    ]
    assert accepted.details == {
        "phase": "opponent_accepted",
        "gold": 500_000,
        "elixir": 500_000,
        "dark_elixir": 100,
        "resource_confidence": 0.95,
        "min_gold": settings.min_gold,
        "min_elixir": settings.min_elixir,
        "min_dark_elixir": settings.min_dark_elixir,
        "min_gold_elixir_sum": settings.min_gold_elixir_sum,
    }
    assert deployment.details == {
        "phase": "deployment_started",
        "combo": settings.combo_name,
        "direction": settings.deployment_direction.value,
    }


def test_confirms_army_review_before_searching_for_the_first_opponent() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                observation(MainScene.ARMY_REVIEW),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )
    events = EventBus()

    engine(port, events).run(FakeToken())

    assert port.calls == [
        "wait:home:30.0",
        "open_attack",
        "wait:match_menu:30.0",
        "find_match",
        "wait_any:army_review,opponent:45.0",
        "confirm_army_attack",
        "wait:opponent:45.0",
        "deploy",
        "wait:result:240.0",
        "read_result_resources",
        "return_home",
        "wait:home:30.0",
    ]
    assert phases(events) == [
        "run_started",
        "home_verified",
        "matchmaking",
        "army_review_confirmed",
        "matchmaking",
        "opponent_accepted",
        "deployment_started",
        "battle_wait",
        "result_loot_unreadable",
        "returned_home",
    ]


def test_skips_rejected_opponents_until_one_is_accepted() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                rejected_opponent(),
                observation(MainScene.BATTLE),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )
    events = EventBus()

    engine(port, events).run(FakeToken())

    published = events.drain()
    skipped = event_for_phase(published, "opponent_skipped")

    assert port.calls.count("skip_opponent") == 1
    assert [event.details["phase"] for event in published][3:5] == [
        "opponent_skipped",
        "opponent_accepted",
    ]
    assert skipped.details == {
        "phase": "opponent_skipped",
        "gold": 499_999,
        "elixir": 500_000,
        "dark_elixir": 100,
        "resource_confidence": 0.95,
        "min_gold": 500_000,
        "min_elixir": 500_000,
        "min_dark_elixir": 100,
        "min_gold_elixir_sum": 1_000_000,
        "skips": 1,
    }


def test_skip_waits_for_opponent_departure_before_requesting_next_opponent() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                rejected_opponent(),
                observation(MainScene.BATTLE),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )

    engine(port, EventBus()).run(FakeToken())

    assert port.calls == [
        "wait:home:30.0",
        "open_attack",
        "wait:match_menu:30.0",
        "find_match",
        "wait_any:army_review,opponent:45.0",
        "skip_opponent",
        "wait_departure:opponent:45.0",
        "wait:opponent:45.0",
        "deploy",
        "wait:result:240.0",
        "read_result_resources",
        "return_home",
        "wait:home:30.0",
    ]


def test_unreadable_opponent_event_keeps_none_values_and_resource_confidence() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                observation(MainScene.OPPONENT, confidence=0.91),
                observation(MainScene.OPPONENT, confidence=0.91),
                observation(MainScene.BATTLE),
            ]
        ),
        deque([True]),
    )
    events = EventBus()

    with pytest.raises(SafetyStop, match="skip limit"):
        engine(port, events, max_opponent_skips=1).run(FakeToken())

    skipped = event_for_phase(events.drain(), "opponent_skipped")
    assert skipped.details == {
        "phase": "opponent_skipped",
        "gold": None,
        "elixir": None,
        "dark_elixir": None,
        "resource_confidence": 0.91,
        "min_gold": 500_000,
        "min_elixir": 500_000,
        "min_dark_elixir": 100,
        "min_gold_elixir_sum": 1_000_000,
        "skips": 1,
    }


def test_unreadable_opponent_is_retried_once_before_acceptance() -> None:
    initial = observation(
        MainScene.OPPONENT,
        gold=700_000,
        elixir=None,
        dark_elixir=400,
    )
    fresh = observation(
        MainScene.OPPONENT,
        gold=600_000,
        elixir=600_000,
        dark_elixir=200,
    )
    port = FakePort(deque([fresh]))
    events = EventBus()
    token = FakeToken()

    engine(port, events)._run_opponent_search(token, initial=initial)

    assert port.calls == ["observe"]
    assert token.waits == [0.5]
    assert "skip_opponent" not in port.calls
    assert [event.details["phase"] for event in events.drain()] == [
        "opponent_resource_retry",
        "opponent_accepted",
    ]


def test_two_unreadable_opponent_frames_are_skipped_without_old_values() -> None:
    initial = observation(
        MainScene.OPPONENT,
        confidence=0.91,
        gold=700_000,
        elixir=None,
        dark_elixir=400,
    )
    retry = observation(
        MainScene.OPPONENT,
        confidence=0.88,
        gold=None,
        elixir=600_000,
        dark_elixir=None,
    )
    port = FakePort(deque([retry, observation(MainScene.BATTLE)]))
    events = EventBus()
    token = FakeToken()

    with pytest.raises(SafetyStop, match="skip limit"):
        engine(port, events, max_opponent_skips=1)._run_opponent_search(
            token,
            initial=initial,
        )

    skipped = event_for_phase(events.drain(), "opponent_skipped")
    assert port.calls.count("observe") == 1
    assert port.calls.count("skip_opponent") == 1
    assert skipped.details["gold"] is None
    assert skipped.details["elixir"] == 600_000
    assert skipped.details["dark_elixir"] is None
    assert skipped.details["resource_confidence"] == 0.88


def test_readable_opponent_has_no_retry_delay() -> None:
    port = FakePort(deque())
    token = FakeToken()

    engine(port, EventBus())._run_opponent_search(token, initial=accepted_opponent())

    assert "observe" not in port.calls
    assert token.waits == []


@pytest.mark.parametrize(
    "fresh",
    [
        observation(MainScene.OPPONENT, confidence=0.1),
        observation(MainScene.BATTLE),
    ],
    ids=("untrusted", "not-opponent"),
)
def test_unreadable_opponent_retry_safety_stops_on_invalid_fresh_scene(
    fresh: MainObservation,
) -> None:
    initial = observation(
        MainScene.OPPONENT,
        gold=700_000,
        elixir=None,
        dark_elixir=400,
    )
    port = FakePort(deque([fresh]))
    events = EventBus()

    with pytest.raises(SafetyStop, match="confirmed opponent"):
        engine(port, events)._run_opponent_search(FakeToken(), initial=initial)

    assert port.calls == ["observe"]
    assert phases(events) == ["opponent_resource_retry"]


def test_reaching_skip_limit_stops_before_another_opponent_is_requested() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                rejected_opponent(),
                observation(MainScene.BATTLE),
                rejected_opponent(),
                observation(MainScene.BATTLE),
            ]
        ),
        deque([True]),
    )

    with pytest.raises(SafetyStop, match="skip limit"):
        engine(port, EventBus(), max_opponent_skips=2).run(FakeToken())

    assert port.calls.count("skip_opponent") == 2
    assert port.calls.count("wait_departure:opponent:45.0") == 2
    assert port.calls.count("wait_any:army_review,opponent:45.0") == 1
    assert port.calls.count("wait:opponent:45.0") == 1


def test_untrusted_observation_stops_before_any_action() -> None:
    port = FakePort(deque([observation(MainScene.UNKNOWN, confidence=0.0)]))

    with pytest.raises(SafetyStop, match="confirmed home"):
        engine(port, EventBus()).run(FakeToken())

    assert port.calls == ["wait:home:30.0"]


def test_engine_uses_the_port_scene_confirmation_gate() -> None:
    port = FakePort(
        deque([observation(MainScene.HOME, confidence=0.9)]),
        confirmed=False,
    )

    with pytest.raises(SafetyStop, match="confirmed home"):
        engine(port, EventBus()).run(FakeToken())

    assert port.calls == ["wait:home:30.0"]


def test_invalid_or_missing_combo_safety_stop_propagates() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                accepted_opponent(),
            ]
        ),
        deque([True]),
        deploy_error=SafetyStop("Validated deployment could not be executed"),
    )

    with pytest.raises(SafetyStop, match="deployment"):
        engine(port, EventBus()).run(FakeToken())

    assert port.calls[-1] == "deploy"


def test_disabled_army_wait_rechecks_then_stops_at_the_bounded_timeout() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
            ]
        ),
        deque([False, False]),
    )
    token = FakeToken()
    events = EventBus()

    with pytest.raises(SafetyStop, match="army"):
        engine(port, events, army_wait_timeout_s=10.0, army_recheck_s=5.0).run(token)

    assert token.waits == [5.0, 5.0]
    assert phases(events) == [
        "run_started",
        "home_verified",
        "waiting_army",
        "home_verified",
        "waiting_army",
    ]


def test_cancellation_checkpoint_prevents_later_transition_actions() -> None:
    port = FakePort(
        deque([observation(MainScene.HOME), observation(MainScene.MATCH_MENU)]),
        deque([True]),
    )

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, EventBus()).run(FakeToken(stop_at_checkpoint=4))

    assert port.calls == ["wait:home:30.0", "open_attack", "wait:match_menu:30.0"]


def port_before_late_transition(transition: str) -> FakePort:
    if transition == "skip_opponent":
        return FakePort(
            deque(
                [
                    observation(MainScene.HOME),
                    observation(MainScene.MATCH_MENU),
                    rejected_opponent(),
                ]
            ),
            deque([True]),
        )
    if transition == "deploy":
        return FakePort(
            deque(
                [
                    observation(MainScene.HOME),
                    observation(MainScene.MATCH_MENU),
                    accepted_opponent(),
                ]
            ),
            deque([True]),
        )
    return FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                accepted_opponent(),
                observation(MainScene.RESULT),
            ]
        ),
        deque([True]),
    )


@pytest.mark.parametrize(
    ("transition", "stop_at", "expected_calls"),
    [
        (
            "skip_opponent",
            6,
            [
                "wait:home:30.0",
                "open_attack",
                "wait:match_menu:30.0",
                "find_match",
                "wait_any:army_review,opponent:45.0",
            ],
        ),
        (
            "deploy",
            6,
            [
                "wait:home:30.0",
                "open_attack",
                "wait:match_menu:30.0",
                "find_match",
                "wait_any:army_review,opponent:45.0",
            ],
        ),
        (
            "return_home",
            8,
            [
                "wait:home:30.0",
                "open_attack",
                "wait:match_menu:30.0",
                "find_match",
                "wait_any:army_review,opponent:45.0",
                "deploy",
                "wait:result:240.0",
            ],
        ),
    ],
)
def test_cancellation_stops_before_each_late_transition(
    transition: str,
    stop_at: int,
    expected_calls: list[str],
) -> None:
    port = port_before_late_transition(transition)

    with pytest.raises(RuntimeError, match="stopped"):
        engine(port, EventBus()).run(FakeToken(stop_at_checkpoint=stop_at))

    assert port.calls == expected_calls
    assert transition not in port.calls


def test_continuous_mode_does_not_start_a_second_battle_after_test_only_maximum() -> None:
    port = FakePort(
        deque(
            [
                observation(MainScene.HOME),
                observation(MainScene.MATCH_MENU),
                accepted_opponent(),
                observation(MainScene.RESULT),
                observation(MainScene.HOME),
            ]
        ),
        deque([True]),
    )

    engine(port, EventBus(), continuous=True, max_battles=1).run(FakeToken())

    assert port.calls.count("open_attack") == 1


def test_positive_battle_limit_runs_that_many_complete_battles() -> None:
    observations = [observation(MainScene.HOME)]
    observations.extend(
        observation(scene)
        if scene is not MainScene.OPPONENT
        else accepted_opponent()
        for _ in range(3)
        for scene in (
            MainScene.MATCH_MENU,
            MainScene.OPPONENT,
            MainScene.RESULT,
            MainScene.HOME,
        )
    )
    port = FakePort(deque(observations), deque([True, True, True]))

    engine(port, EventBus(), max_battles=3).run(FakeToken())

    assert port.calls.count("open_attack") == 3
    assert port.calls.count("return_home") == 3
