#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    Frame,
    UserTurnResponseCancelFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_stop import EagerUserTurnStopStrategy, ExactMatch
from pipecat.turns.user_turn_strategies import (
    EagerUserTurnStrategies,
    ExternalUserTurnStrategies,
)


class Predictor(EagerEndOfTurnSTTServiceMixin, FrameProcessor):
    """Stands in for an STT service that predicts the end of a turn."""

    def __init__(self, *, enable_eager_end_of_turn: bool = True, **kwargs):
        super().__init__(enable_eager_end_of_turn=enable_eager_end_of_turn, **kwargs)
        self.pushed: list[Frame] = []

    async def push_frame(self, frame: Frame, direction=FrameDirection.DOWNSTREAM):
        self.pushed.append(frame)

    async def predict(self, text: str):
        """Reports that the user's turn has probably ended with ``text``."""
        await self._push_eager_end_of_turn(text, user_id="user")

    async def withdraw(self):
        """Reports that the user kept talking after a prediction."""
        await self._cancel_eager_end_of_turn()

    def commit(self):
        """Reports that the turn was committed."""
        self._clear_eager_end_of_turn()


class TestEagerEndOfTurnMixin(unittest.IsolatedAsyncioTestCase):
    async def test_a_prediction_is_followed_by_its_withdrawal(self):
        service = Predictor()

        await service.predict("book a flight")
        assert service.eager_end_of_turn_pending

        await service.withdraw()

        prediction, withdrawal = service.pushed
        assert isinstance(prediction, EagerTranscriptionFrame)
        assert prediction.text == "book a flight"
        assert prediction.user_id == "user"
        assert isinstance(withdrawal, UserTurnResponseCancelFrame)
        assert not service.eager_end_of_turn_pending

    async def test_a_committed_turn_resolves_the_prediction_without_withdrawing_it(self):
        service = Predictor()

        await service.predict("book a flight")
        service.commit()
        # A committed turn settles the prediction on its own; withdrawing it
        # afterwards would discard a response the committed transcript may keep.
        await service.withdraw()

        assert not any(isinstance(f, UserTurnResponseCancelFrame) for f in service.pushed)
        assert not service.eager_end_of_turn_pending

    async def test_withdrawing_without_a_prediction_does_nothing(self):
        service = Predictor()

        await service.withdraw()
        service.commit()

        assert service.pushed == []
        assert not service.eager_end_of_turn_pending


class TestEagerEndOfTurnIsOptIn(unittest.IsolatedAsyncioTestCase):
    async def test_predictions_are_not_reported_while_it_is_off(self):
        # A service reports what its protocol gives it either way; the mixin is
        # what decides whether the prediction goes anywhere.
        service = Predictor(enable_eager_end_of_turn=False)

        await service.predict("book a flight")
        await service.withdraw()
        service.commit()

        assert service.pushed == []
        assert not service.eager_end_of_turn_pending
        assert not service.eager_end_of_turn_enabled

    def test_it_builds_eager_strategies_only_when_enabled(self):
        assert isinstance(
            Predictor().eager_user_turn_strategies(enable_interruptions=True),
            EagerUserTurnStrategies,
        )
        assert (
            Predictor(enable_eager_end_of_turn=False).eager_user_turn_strategies(
                enable_interruptions=True
            )
            is None
        )

    def test_the_eager_strategies_carry_the_match_policy_and_interruptions(self):
        service = Predictor(eager_match_policy=ExactMatch())

        strategies = service.eager_user_turn_strategies(enable_interruptions=False)

        assert strategies is not None
        assert isinstance(strategies.stop[0], EagerUserTurnStopStrategy)
        assert isinstance(strategies.stop[0].match_policy, ExactMatch)
        assert strategies.enable_interruptions is False

    def test_the_deprecated_recommendation_falls_back_to_external_strategies(self):
        with self.assertWarns(DeprecationWarning):
            recommended = Predictor().recommended_user_turn_strategies(enable_interruptions=True)
        assert isinstance(recommended, EagerUserTurnStrategies)

        with self.assertWarns(DeprecationWarning):
            recommended = Predictor(
                enable_eager_end_of_turn=False
            ).recommended_user_turn_strategies(enable_interruptions=True)
        assert isinstance(recommended, ExternalUserTurnStrategies)
        assert not isinstance(recommended, EagerUserTurnStrategies)
