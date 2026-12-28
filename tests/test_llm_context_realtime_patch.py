#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMContextRealtimePatch."""

import copy
import unittest

from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.aggregators.llm_context_realtime_patch import (
    LLMContextRealtimePatch,
    LLMContextRealtimePatchInsertion,
)


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def _same_objects(messages, expected):
    return len(messages) == len(expected) and all(
        message is other for message, other in zip(messages, expected)
    )


class TestLLMContextRealtimePatch(unittest.TestCase):
    """Tests for diffing two message lists into an LLMContextRealtimePatch and applying it."""

    def setUp(self):
        self.system = {"role": "system", "content": "You are helpful."}
        self.question = _user("What's the weather?")
        self.answer = _assistant("It's sunny.")
        self.messages = [self.system, self.question, self.answer]

    # -- Diffing -------------------------------------------------------------

    def test_an_unchanged_list_gives_an_empty_patch(self):
        patch = LLMContextRealtimePatch.from_diff(self.messages, list(self.messages))

        self.assertEqual(patch, LLMContextRealtimePatch())

    def test_diffing_leaves_the_messages_unchanged(self):
        LLMContextRealtimePatch.from_diff(self.messages, [_user("Something else.")])

        self.assertTrue(_same_objects(self.messages, [self.system, self.question, self.answer]))

    def test_a_dropped_message_is_removed(self):
        patch = LLMContextRealtimePatch.from_diff(self.messages, [self.system, self.question])

        self.assertTrue(_same_objects(patch.removals, [self.answer]))
        self.assertEqual(patch.insertions, [])

    def test_a_new_message_is_inserted_after_the_kept_message_before_it(self):
        note = {"role": "developer", "content": "The user is a pilot."}

        patch = LLMContextRealtimePatch.from_diff(
            self.messages, [self.system, note, self.question, self.answer]
        )

        self.assertEqual(patch.removals, [])
        self.assertEqual(len(patch.insertions), 1)
        self.assertIs(patch.insertions[0].after, self.system)
        self.assertTrue(_same_objects(patch.insertions[0].messages, [note]))

    def test_a_new_message_at_the_front_is_inserted_at_the_start(self):
        note = {"role": "developer", "content": "The user is a pilot."}

        patch = LLMContextRealtimePatch.from_diff(self.messages, [note, *self.messages])

        self.assertEqual(
            patch.insertions, [LLMContextRealtimePatchInsertion(after=None, messages=[note])]
        )

    def test_a_whole_new_list_removes_every_message_and_inserts_at_the_start(self):
        fresh = [_user("Start over.")]

        patch = LLMContextRealtimePatch.from_diff(self.messages, fresh)

        self.assertTrue(_same_objects(patch.removals, self.messages))
        self.assertEqual(
            patch.insertions, [LLMContextRealtimePatchInsertion(after=None, messages=fresh)]
        )

    def test_an_empty_new_list_removes_every_message(self):
        patch = LLMContextRealtimePatch.from_diff(self.messages, [])

        self.assertTrue(_same_objects(patch.removals, self.messages))
        self.assertEqual(patch.insertions, [])

    def test_new_messages_in_separate_places_are_inserted_as_separate_groups(self):
        first = {"role": "developer", "content": "First note."}
        second = {"role": "developer", "content": "Second note."}

        patch = LLMContextRealtimePatch.from_diff(
            self.messages, [self.system, first, self.question, self.answer, second]
        )

        self.assertEqual(len(patch.insertions), 2)
        self.assertIs(patch.insertions[0].after, self.system)
        self.assertTrue(_same_objects(patch.insertions[0].messages, [first]))
        self.assertIs(patch.insertions[1].after, self.answer)
        self.assertTrue(_same_objects(patch.insertions[1].messages, [second]))

    def test_an_equal_copy_of_a_message_keeps_the_message(self):
        copies = copy.deepcopy(self.messages)

        patch = LLMContextRealtimePatch.from_diff(self.messages, copies)

        self.assertEqual(patch, LLMContextRealtimePatch())

    def test_a_copy_changed_in_place_replaces_its_original(self):
        copies = copy.deepcopy(self.messages)
        copies[2]["content"] = "[removed]"

        patch = LLMContextRealtimePatch.from_diff(self.messages, copies)

        self.assertTrue(_same_objects(patch.removals, [self.answer]))
        self.assertEqual(len(patch.insertions), 1)
        self.assertIs(patch.insertions[0].after, self.question)
        self.assertTrue(_same_objects(patch.insertions[0].messages, [copies[2]]))

    def test_dropping_the_first_of_two_equal_messages_removes_only_that_one(self):
        first_yes = _user("Yes.")
        reply = _assistant("Great.")
        second_yes = _user("Yes.")
        messages = [first_yes, reply, second_yes]

        patch = LLMContextRealtimePatch.from_diff(messages, copy.deepcopy([reply, second_yes]))

        self.assertTrue(_same_objects(patch.removals, [first_yes]))
        self.assertEqual(patch.insertions, [])

    def test_a_message_object_in_both_lists_stands_only_for_itself(self):
        first_yes = _user("Yes.")
        reply = _assistant("Great.")
        messages = [first_yes, reply]
        another_yes = _user("Yes.")
        new_messages = [another_yes, reply, first_yes]

        patch = LLMContextRealtimePatch.from_diff(messages, new_messages)
        patch.apply(messages)

        self.assertTrue(_same_objects(messages, new_messages))

    def test_a_moved_message_is_removed_and_inserted_at_its_new_place(self):
        patch = LLMContextRealtimePatch.from_diff(
            self.messages, [self.system, self.answer, self.question]
        )

        self.assertEqual(len(patch.removals), 1)
        self.assertEqual(len(patch.insertions), 1)
        self.assertEqual(len(patch.insertions[0].messages), 1)
        self.assertIs(patch.removals[0], patch.insertions[0].messages[0])

    def test_a_service_specific_message_is_compared_like_any_other(self):
        specific = LLMSpecificMessage(llm="google", message={"parts": [{"text": "hi"}]})
        messages = [self.system, specific, self.question]

        kept = LLMContextRealtimePatch.from_diff(messages, copy.deepcopy(messages))
        dropped = LLMContextRealtimePatch.from_diff(messages, [self.system, self.question])

        self.assertEqual(kept, LLMContextRealtimePatch())
        self.assertTrue(_same_objects(dropped.removals, [specific]))

    # -- Applying ------------------------------------------------------------

    def test_applying_the_patch_gives_the_new_list(self):
        note = {"role": "developer", "content": "A note."}
        new_lists = [
            [],
            list(self.messages),
            [self.system],
            [self.answer],
            [self.system, self.answer],
            [note, *self.messages],
            [*self.messages, note],
            [self.system, note, self.answer],
            [self.answer, self.question, self.system],
            [_user("Start over.")],
            copy.deepcopy(self.messages),
        ]
        for new_messages in new_lists:
            with self.subTest(new_messages=new_messages):
                messages = list(self.messages)

                LLMContextRealtimePatch.from_diff(messages, new_messages).apply(messages)

                self.assertEqual(messages, new_messages)

    def test_applying_keeps_the_kept_message_objects(self):
        messages = list(self.messages)
        copies = copy.deepcopy(self.messages)
        copies[2]["content"] = "[removed]"

        LLMContextRealtimePatch.from_diff(messages, copies).apply(messages)

        self.assertTrue(_same_objects(messages, [self.system, self.question, copies[2]]))

    def test_a_message_added_after_diffing_stays_when_every_message_is_replaced(self):
        messages = list(self.messages)
        fresh = _user("Start over.")
        patch = LLMContextRealtimePatch.from_diff(messages, [fresh])
        late = _assistant("Have a nice day!")
        messages.append(late)

        patch.apply(messages)

        self.assertTrue(_same_objects(messages, [fresh, late]))

    def test_a_message_added_after_diffing_follows_an_insertion_at_the_end(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}
        patch = LLMContextRealtimePatch.from_diff(messages, [*messages, note])
        late = _user("Thanks.")
        messages.append(late)

        patch.apply(messages)

        self.assertTrue(
            _same_objects(messages, [self.system, self.question, self.answer, note, late])
        )

    def test_a_message_object_the_new_list_holds_twice_ends_up_in_both_places(self):
        messages = [self.question, self.answer]
        note = {"role": "developer", "content": "A note."}
        new_messages = [self.answer, self.question, self.answer, note]

        LLMContextRealtimePatch.from_diff(messages, new_messages).apply(messages)

        self.assertTrue(_same_objects(messages, new_messages))

    def test_a_removal_of_a_message_the_list_lost_is_skipped(self):
        messages = list(self.messages)
        patch = LLMContextRealtimePatch.from_diff(messages, [self.system, self.question])
        messages.remove(self.answer)

        patch.apply(messages)

        self.assertTrue(_same_objects(messages, [self.system, self.question]))

    def test_an_insertion_after_a_message_the_list_lost_goes_at_the_end(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}
        patch = LLMContextRealtimePatch.from_diff(
            messages, [self.system, note, self.question, self.answer]
        )
        messages.remove(self.system)

        patch.apply(messages)

        self.assertTrue(_same_objects(messages, [self.question, self.answer, note]))

    def test_an_equal_message_that_is_another_object_is_not_removed(self):
        messages = [_user("Yes."), _assistant("Great.")]
        patch = LLMContextRealtimePatch(removals=[_user("Yes.")])

        patch.apply(messages)

        self.assertEqual(messages, [_user("Yes."), _assistant("Great.")])

    def test_appended_messages_go_at_the_end(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}

        LLMContextRealtimePatch(appends=[note]).apply(messages)

        self.assertTrue(_same_objects(messages, [*self.messages, note]))

    def test_appended_messages_follow_the_messages_the_list_gained(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}
        patch = LLMContextRealtimePatch(appends=[note])
        late = _assistant("Have a nice day!")
        messages.append(late)

        patch.apply(messages)

        self.assertTrue(_same_objects(messages, [*self.messages, late, note]))

    # -- On an LLMContext -----------------------------------------------------

    def test_a_context_applies_a_patch_to_its_messages(self):
        context = LLMContext(messages=list(self.messages))
        fresh = _user("Start over.")
        patch = LLMContextRealtimePatch.from_diff(context.get_messages(), [self.system, fresh])

        context.apply_realtime_patch(patch)

        self.assertTrue(_same_objects(context.get_messages(), [self.system, fresh]))

    def test_a_context_reports_a_patch_once_it_has_applied_it(self):
        context = LLMContext(messages=list(self.messages))
        patch = LLMContextRealtimePatch.from_diff(context.get_messages(), [self.system])

        self.assertFalse(context.has_applied_realtime_patch(patch))
        context.apply_realtime_patch(patch)

        self.assertTrue(context.has_applied_realtime_patch(patch))

    def test_a_context_reports_only_the_patches_it_applied_itself(self):
        context = LLMContext(messages=list(self.messages))
        applied = LLMContextRealtimePatch.from_diff(context.get_messages(), [self.system])
        equal_patch = LLMContextRealtimePatch.from_diff(context.get_messages(), [self.system])
        context.apply_realtime_patch(applied)

        self.assertEqual(applied, equal_patch)
        self.assertFalse(context.has_applied_realtime_patch(equal_patch))
        self.assertFalse(LLMContext().has_applied_realtime_patch(applied))

    def test_applying_a_patch_to_a_list_leaves_a_context_without_it(self):
        context = LLMContext(messages=list(self.messages))
        patch = LLMContextRealtimePatch.from_diff(context.get_messages(), [self.system])

        patch.apply(list(context.get_messages()))

        self.assertFalse(context.has_applied_realtime_patch(patch))
        self.assertTrue(_same_objects(context.get_messages(), self.messages))
