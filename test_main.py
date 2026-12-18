import asyncio
import logging
import random
import sys
import unittest
from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import GetChat
from aiogram.types import (
    Chat,
    ChatMemberLeft,
    ChatMemberMember,
    ChatMemberUpdated,
    Message,
    MessageOriginChannel,
    ReactionTypeEmoji,
    Update,
    User,
)

import main as app


def fake_token(number: int = 1) -> str:
    return f"{100000000 + number}:" + chr(64 + number) * 35


def base_env() -> dict[str, str]:
    return {
        "BOT_TOKENS": f"{fake_token(1)},{fake_token(2)}",
        "OWNER_ID": "42",
        "ALLOWED_CHAT_IDS": "-1001234567890, -1009876543210",
    }


class ConfigTests(unittest.TestCase):
    def test_loads_valid_config(self):
        config = app.load_config(base_env())
        self.assertEqual(config.tokens, (fake_token(1), fake_token(2)))
        self.assertEqual(config.owner_id, 42)
        self.assertEqual(config.allowed_chat_ids, frozenset({-1001234567890, -1009876543210}))
        self.assertEqual(config.reaction_weights, ())

    def test_loads_and_normalizes_reaction_weights(self):
        config = app.load_config(base_env() | {"REACTION_WEIGHTS": "❤️:90, 🔥:5"})
        self.assertEqual(config.reaction_weights, (("❤", 90), ("🔥", 5)))

    def test_invalid_weights_rejected(self):
        bad_weights = ["👎:90", "❤:0", "❤:-5", "❤:abc", "❤", "❤:60,🔥:50", "❤:10,❤:20", "🦖:10", ",", "❤:50:10"]
        for raw in bad_weights:
            with self.subTest(raw=raw):
                with self.assertRaises(app.ConfigError):
                    app.load_config(base_env() | {"REACTION_WEIGHTS": raw})

    def test_positive_reactions_are_official_and_safe(self):
        self.assertEqual(len(app.POSITIVE_REACTIONS), len(set(app.POSITIVE_REACTIONS)))
        for emoji in app.POSITIVE_REACTIONS:
            self.assertIn(emoji, app.DEFAULT_REACTIONS)
        for emoji in ("👎", "🤬", "😢", "💩", "🤮", "🖕", "😡", "💔"):
            self.assertNotIn(emoji, app.POSITIVE_SET)

    def test_bot_titles_do_not_count_manager_as_worker(self):
        self.assertEqual(app.bot_title(1), "Управляющий бот")
        self.assertEqual(app.bot_title(2), "Рабочий бот #1")
        self.assertEqual(app.bot_title(3), "Рабочий бот #2")

    def test_any_number_of_bots_supported(self):
        tokens = ",".join(fake_token(number) for number in range(1, 16))
        config = app.load_config(base_env() | {"BOT_TOKENS": tokens})
        self.assertEqual(len(config.tokens), 15)

    def test_bad_token_error_does_not_leak_value(self):
        env = base_env() | {"BOT_TOKENS": "definitely-not-a-token"}
        with self.assertRaises(app.ConfigError) as ctx:
            app.load_config(env)
        self.assertNotIn("definitely-not-a-token", str(ctx.exception))

    def test_duplicate_and_empty_tokens_rejected(self):
        token = fake_token(1)
        with self.assertRaises(app.ConfigError):
            app.load_config(base_env() | {"BOT_TOKENS": f"{token},{token}"})
        with self.assertRaises(app.ConfigError):
            app.load_config(base_env() | {"BOT_TOKENS": " , "})

    def test_bad_owner_and_empty_chats_rejected(self):
        with self.assertRaises(app.ConfigError):
            app.load_config(base_env() | {"OWNER_ID": "abc"})
        with self.assertRaises(app.ConfigError):
            app.load_config(base_env() | {"ALLOWED_CHAT_IDS": ""})


class AlbumDedupTests(unittest.TestCase):
    def test_same_album_reacted_once_per_chat(self):
        dedup = app.AlbumDedup(ttl=10)
        self.assertTrue(dedup.is_first(1, "album", now=100))
        self.assertFalse(dedup.is_first(1, "album", now=101))
        self.assertTrue(dedup.is_first(1, "other", now=101))
        self.assertTrue(dedup.is_first(2, "album", now=101))
        self.assertTrue(dedup.is_first(1, "album", now=111))


class ReactionChoiceTests(unittest.TestCase):
    def test_empty_candidates(self):
        self.assertIsNone(app.pick_reaction((), (("❤", 90),), random.Random(0)))

    def test_ninety_percent_heart_and_only_allowed_candidates(self):
        rng = random.Random(2026)
        draws = [app.pick_reaction(app.POSITIVE_REACTIONS, (("❤", 90),), rng) for _ in range(20000)]
        share = draws.count("❤") / len(draws)
        self.assertGreater(share, 0.88)
        self.assertLess(share, 0.92)
        self.assertTrue(set(draws) <= set(app.POSITIVE_REACTIONS))

    def test_full_weight_excludes_other_reactions(self):
        for seed in range(50):
            self.assertEqual(app.pick_reaction(("❤", "👍"), (("❤", 100),), random.Random(seed)), "❤")

    def test_weighted_emoji_not_in_channel_falls_back_to_available(self):
        rng = random.Random(3)
        draws = {app.pick_reaction(("👍", "🔥"), (("❤", 100),), rng) for _ in range(200)}
        self.assertEqual(draws, {"👍", "🔥"})

    def test_multiple_weights_and_rest_share(self):
        rng = random.Random(4)
        weights = (("❤", 90), ("🔥", 5))
        draws = [app.pick_reaction(app.POSITIVE_REACTIONS, weights, rng) for _ in range(20000)]
        counts = Counter(draws)
        total = len(draws)
        self.assertGreater(counts["❤"] / total, 0.88)
        self.assertLess(counts["❤"] / total, 0.92)
        self.assertGreater(counts["🔥"] / total, 0.04)
        self.assertLess(counts["🔥"] / total, 0.06)
        rest = (total - counts["❤"] - counts["🔥"]) / total
        self.assertGreater(rest, 0.04)
        self.assertLess(rest, 0.06)
        self.assertNotIn("👎", counts)


class RedactionTests(unittest.TestCase):
    def test_formatter_hides_token_in_message_and_traceback(self):
        token = fake_token(1)
        formatter = app.RedactingFormatter("%(message)s")
        record = logging.LogRecord("test", logging.ERROR, __file__, 1, "token=%s", (token,), None)
        self.assertNotIn(token, formatter.format(record))
        try:
            raise RuntimeError(f"https://api.telegram.org/bot{token}/getMe")
        except RuntimeError:
            exc_record = logging.LogRecord("test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
        output = formatter.format(exc_record)
        self.assertNotIn(token, output)
        self.assertIn("<token>", output)


def make_message(
    chat_id: int,
    message_id: int,
    chat_type: str = "private",
    user_id: int | None = None,
    media_group_id: str | None = None,
    text: str | None = None,
    forward_origin: MessageOriginChannel | None = None,
) -> Message:
    user = User(id=user_id, is_bot=False, first_name="User") if user_id is not None else None
    return Message(
        message_id=message_id,
        date=datetime.now(timezone.utc),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=user,
        media_group_id=media_group_id,
        text=text,
        forward_origin=forward_origin,
    )


class FakeBot:
    def __init__(
        self,
        available_reactions: dict[int, list[ReactionTypeEmoji] | None] | None = None,
        titles: dict[int, str] | None = None,
    ):
        self.calls: list[dict] = []
        self.get_chat_calls: list[int] = []
        self.messages: list[dict] = []
        self.fail_message_ids: set[int] = set()
        self.available_reactions = available_reactions or {}
        self.titles = titles or {}

    async def set_message_reaction(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("message_id") in self.fail_message_ids:
            raise TelegramBadRequest(method=GetChat(chat_id=0), message="message not found")
        return True

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)
        return True

    async def get_chat(self, chat_id):
        self.get_chat_calls.append(chat_id)
        return SimpleNamespace(
            available_reactions=self.available_reactions.get(chat_id),
            title=self.titles.get(chat_id),
        )


class FakeSession:
    def __init__(self):
        self.methods: list = []

    async def __call__(self, bot, method, timeout=None):
        self.methods.append(method)
        return True

    async def close(self):
        pass


def runtime_config(chat_ids: set[int], weights=()) -> app.Config:
    return app.Config(
        tokens=(fake_token(1),),
        owner_id=42,
        allowed_chat_ids=frozenset(chat_ids),
        reaction_weights=weights,
    )


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_owner_filter(self):
        owner_filter = app.OwnerOnly(42)
        self.assertTrue(await owner_filter(make_message(42, 1, user_id=42)))
        self.assertFalse(await owner_filter(make_message(42, 2, user_id=7)))
        self.assertFalse(await owner_filter(make_message(-100, 3, chat_type="channel")))

    async def test_channel_posts_album_and_allowed_chat(self):
        allowed_chat = -1001234567890
        config = runtime_config({allowed_chat}, weights=(("❤", 100),))
        fake_bot = FakeBot()
        runtime = app.BotRuntime(fake_bot, "test-bot", config, index=1, total=1, delays=(0, 0), rng=random.Random(7))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))

        posts = [
            make_message(allowed_chat, 10, "channel", media_group_id="g1"),
            make_message(allowed_chat, 11, "channel", media_group_id="g1"),
            make_message(-1009999999999, 12, "channel"),
            make_message(allowed_chat, 13, "channel", media_group_id="g2"),
            make_message(allowed_chat, 14, "channel"),
        ]
        try:
            for update_id, post in enumerate(posts, 1):
                await dp.feed_update(bot, Update(update_id=update_id, channel_post=post))
            pending = list(runtime.pending)
            if pending:
                await asyncio.gather(*pending)
        finally:
            await bot.session.close()

        self.assertEqual([call["message_id"] for call in fake_bot.calls], [10, 13, 14])
        self.assertTrue(all(call["chat_id"] == allowed_chat for call in fake_bot.calls))
        self.assertTrue(all(call["reaction"][0].emoji == "❤" for call in fake_bot.calls))
        self.assertEqual(fake_bot.get_chat_calls, [allowed_chat])
        stats = runtime.stats.for_chat(allowed_chat)
        self.assertEqual((stats.posts, stats.scheduled, stats.sent, stats.failed, stats.skipped), (4, 3, 3, 0, 1))

    async def test_uses_only_allowed_positive_reactions_per_channel(self):
        chat_a = -1001111111111
        chat_b = -1002222222222
        config = runtime_config({chat_a, chat_b}, weights=(("❤", 100),))
        fake_bot = FakeBot({
            chat_a: [ReactionTypeEmoji(emoji="👍"), ReactionTypeEmoji(emoji="❤"), ReactionTypeEmoji(emoji="👎")],
            chat_b: [ReactionTypeEmoji(emoji="🔥"), ReactionTypeEmoji(emoji="😢")],
        })
        runtime = app.BotRuntime(fake_bot, "test-bot", config, index=1, total=1, delays=(0, 0), rng=random.Random(1))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))
        try:
            await dp.feed_update(bot, Update(update_id=1, channel_post=make_message(chat_a, 20, "channel")))
            await dp.feed_update(bot, Update(update_id=2, channel_post=make_message(chat_b, 21, "channel")))
            pending = list(runtime.pending)
            if pending:
                await asyncio.gather(*pending)
        finally:
            await bot.session.close()

        chosen = {call["chat_id"]: call["reaction"][0].emoji for call in fake_bot.calls}
        self.assertEqual(chosen, {chat_a: "❤", chat_b: "🔥"})
        self.assertEqual(set(fake_bot.get_chat_calls), {chat_a, chat_b})
        self.assertEqual(len(fake_bot.get_chat_calls), 2)

    async def test_channel_without_positive_reactions_is_skipped(self):
        chat_id = -1003333333333
        config = runtime_config({chat_id})
        fake_bot = FakeBot({chat_id: [ReactionTypeEmoji(emoji="👎"), ReactionTypeEmoji(emoji="🤬")]})
        runtime = app.BotRuntime(fake_bot, "test-bot", config, index=1, total=1, delays=(0, 0))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))
        try:
            await dp.feed_update(bot, Update(update_id=1, channel_post=make_message(chat_id, 30, "channel")))
        finally:
            await bot.session.close()
        self.assertEqual(fake_bot.calls, [])
        self.assertEqual(runtime.pending, set())

    async def test_get_chat_error_skips_reaction(self):
        chat_id = -1004444444444
        config = runtime_config({chat_id}, weights=(("❤", 100),))

        class FailingBot(FakeBot):
            async def get_chat(self, chat_id):
                self.get_chat_calls.append(chat_id)
                raise TelegramBadRequest(method=GetChat(chat_id=chat_id), message="boom")

        fake_bot = FailingBot()
        runtime = app.BotRuntime(fake_bot, "test-bot", config, index=1, total=1, delays=(0, 0))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))
        try:
            await dp.feed_update(bot, Update(update_id=1, channel_post=make_message(chat_id, 31, "channel")))
        finally:
            await bot.session.close()
        self.assertEqual(fake_bot.calls, [])
        self.assertEqual(runtime.pending, set())
        self.assertEqual(fake_bot.get_chat_calls, [chat_id])
        stats = runtime.stats.for_chat(chat_id)
        self.assertEqual((stats.posts, stats.scheduled, stats.sent, stats.failed, stats.skipped), (1, 0, 0, 0, 1))

    async def test_pause_blocks_new_reactions_and_resume_enables(self):
        chat_id = -1001234567890
        config = runtime_config({chat_id}, weights=(("❤", 100),))
        fake_bot = FakeBot()
        runtime = app.BotRuntime(fake_bot, "test-bot", config, index=1, total=1, delays=(0, 0))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))
        runtime.controller.paused = True
        try:
            await dp.feed_update(bot, Update(update_id=1, channel_post=make_message(chat_id, 40, "channel")))
            self.assertEqual(runtime.pending, set())
            runtime.controller.paused = False
            await dp.feed_update(bot, Update(update_id=2, channel_post=make_message(chat_id, 41, "channel")))
            pending = list(runtime.pending)
            if pending:
                await asyncio.gather(*pending)
        finally:
            await bot.session.close()
        self.assertEqual([call["message_id"] for call in fake_bot.calls], [41])
        stats = runtime.stats.for_chat(chat_id)
        self.assertEqual((stats.posts, stats.scheduled, stats.sent, stats.failed, stats.skipped), (2, 1, 1, 0, 1))

    async def test_bot_leaves_only_disallowed_chats(self):
        allowed_chat = -1001234567890
        disallowed_chat = -1007777777777
        config = runtime_config({allowed_chat})
        runtime = app.BotRuntime(FakeBot(), "test-bot", config, index=1, total=1, delays=(0, 0))
        dp = app.build_dispatcher(runtime)
        bot = Bot(token=fake_token(1))
        bot_user = User(id=100000001, is_bot=True, first_name="Bot")
        owner = User(id=42, is_bot=False, first_name="Owner")

        def membership_update(update_id: int, chat_id: int, chat_type: str) -> Update:
            event = ChatMemberUpdated(
                chat=Chat(id=chat_id, type=chat_type),
                from_user=owner,
                date=datetime.now(timezone.utc),
                old_chat_member=ChatMemberLeft(user=bot_user),
                new_chat_member=ChatMemberMember(user=bot_user),
            )
            return Update(update_id=update_id, my_chat_member=event)

        with patch.object(bot, "leave_chat", new=AsyncMock()) as leave_chat:
            try:
                await dp.feed_update(bot, membership_update(1, disallowed_chat, "supergroup"))
                await dp.feed_update(bot, membership_update(2, allowed_chat, "channel"))
            finally:
                await bot.session.close()

        leave_chat.assert_awaited_once_with(disallowed_chat)

    async def test_mass_reaction_reports_every_post(self):
        chat_id = -1001234567890
        config = app.Config(
            tokens=(fake_token(1), fake_token(2)),
            owner_id=42,
            allowed_chat_ids=frozenset({chat_id}),
            reaction_weights=(),
        )
        controller = app.Controller(config)
        fake_bot = FakeBot(titles={chat_id: "Тестовый канал"})
        fake_bot.fail_message_ids.add(11)
        runtime = app.BotRuntime(fake_bot, "manager", config, 1, 2, delays=(0, 0), controller=controller)
        info = await runtime.channels.channel_info(runtime.bot, chat_id)
        self.assertIsNotNone(info)
        allowed, title = info
        with patch.object(app, "MASS_REACTION_DELAY", 0.0):
            await app.run_mass_reactions([(runtime, allowed)], chat_id, 10, 12, "❤", title)

        reports = [item["text"] for item in fake_bot.messages]
        self.assertEqual(len(reports), 4)
        self.assertIn("✅", reports[0])
        self.assertIn("10", reports[0])
        self.assertIn("❌", reports[1])
        self.assertIn("11", reports[1])
        self.assertIn("✅", reports[2])
        self.assertIn("12", reports[2])
        self.assertIn("успешно 2, ошибок 1", reports[3])
        stats = runtime.stats.for_chat(chat_id)
        self.assertEqual((stats.sent, stats.failed), (2, 1))

    async def test_mass_reaction_uses_all_available_bots(self):
        chat_id = -1001234567890
        config = app.Config(
            tokens=(fake_token(1), fake_token(2)),
            owner_id=42,
            allowed_chat_ids=frozenset({chat_id}),
            reaction_weights=(),
        )
        controller = app.Controller(config)
        manager_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        worker_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        manager_runtime = app.BotRuntime(manager_fake, "manager", config, 1, 2, delays=(0, 0), controller=controller)
        worker_runtime = app.BotRuntime(worker_fake, "worker", config, 2, 2, delays=(0, 0), controller=controller)
        controller.register(manager_runtime)
        controller.register(worker_runtime)
        info_manager = await manager_runtime.channels.channel_info(manager_fake, chat_id)
        info_worker = await worker_runtime.channels.channel_info(worker_fake, chat_id)
        self.assertIsNotNone(info_manager)
        self.assertIsNotNone(info_worker)
        with patch.object(app, "MASS_REACTION_DELAY", 0.0):
            await app.run_mass_reactions(
                [(manager_runtime, info_manager[0]), (worker_runtime, info_worker[0])],
                chat_id, 10, 11, "❤", info_manager[1], report_bot=manager_fake,
            )

        self.assertEqual([call["message_id"] for call in manager_fake.calls], [10, 11])
        self.assertEqual([call["message_id"] for call in worker_fake.calls], [10, 11])
        reports = [item["text"] for item in manager_fake.messages]
        self.assertEqual(len(reports), 5)
        self.assertTrue(all("✅" in text for text in reports[:4]))
        self.assertIn("ботов 2, успешно 4, ошибок 0", reports[-1])
        self.assertTrue(any("Рабочий бот #1" in text for text in reports[:4]))
        self.assertEqual(manager_runtime.stats.for_chat(chat_id).sent, 2)
        self.assertEqual(worker_runtime.stats.for_chat(chat_id).sent, 2)

    async def test_reactall_falls_back_to_worker_with_channel_access(self):
        class NoChatBot(FakeBot):
            async def get_chat(self, chat_id):
                self.get_chat_calls.append(chat_id)
                raise TelegramBadRequest(method=GetChat(chat_id=chat_id), message="chat not found")

        chat_id = -1001234567890
        config = app.Config(
            tokens=(fake_token(1), fake_token(2)),
            owner_id=42,
            allowed_chat_ids=frozenset({chat_id}),
            reaction_weights=(),
        )
        controller = app.Controller(config)
        manager_fake = NoChatBot(titles={chat_id: "Тестовый канал"})
        worker_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        manager_runtime = app.BotRuntime(manager_fake, "manager", config, 1, 2, delays=(0, 0), controller=controller)
        worker_runtime = app.BotRuntime(worker_fake, "worker", config, 2, 2, delays=(0, 0), controller=controller)
        controller.register(manager_runtime)
        controller.register(worker_runtime)
        dp = app.build_dispatcher(manager_runtime)
        session = FakeSession()
        bot = Bot(token=fake_token(1), session=session)
        try:
            with patch.object(app, "MASS_REACTION_DELAY", 0.0):
                message = make_message(42, 200, user_id=42, text=f"/reactall {chat_id} 5 5 ❤️")
                await dp.feed_update(bot, Update(update_id=1, message=message))
                self.assertIn("ботов: 1 (Рабочий бот #1)", session.methods[-1].text)
                task = controller.mass_task
                self.assertIsNotNone(task)
                await task
                await asyncio.sleep(0)
        finally:
            await bot.session.close()

        self.assertEqual([call["message_id"] for call in worker_fake.calls], [5])
        self.assertEqual(manager_fake.calls, [])
        reports = [item["text"] for item in manager_fake.messages]
        self.assertEqual(len(reports), 2)
        self.assertIn("✅", reports[0])
        self.assertIn("Массовая реакция завершена", reports[1])

    async def test_forwarded_post_reactions_use_all_available_bots(self):
        chat_id = -1001234567890
        config = app.Config(
            tokens=(fake_token(1), fake_token(2)),
            owner_id=42,
            allowed_chat_ids=frozenset({chat_id}),
            reaction_weights=(),
        )
        controller = app.Controller(config)
        manager_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        worker_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        manager_runtime = app.BotRuntime(manager_fake, "manager", config, 1, 2, delays=(0, 0), controller=controller)
        worker_runtime = app.BotRuntime(worker_fake, "worker", config, 2, 2, delays=(0, 0), controller=controller)
        controller.register(manager_runtime)
        controller.register(worker_runtime)
        dp = app.build_dispatcher(manager_runtime)
        session = FakeSession()
        bot = Bot(token=fake_token(1), session=session)
        origin = MessageOriginChannel(
            type="channel",
            date=datetime.now(timezone.utc),
            chat=Chat(id=chat_id, type="channel"),
            message_id=77,
        )
        forwarded = make_message(42, 201, user_id=42, forward_origin=origin)
        bad_origin = MessageOriginChannel(
            type="channel",
            date=datetime.now(timezone.utc),
            chat=Chat(id=-1009999999999, type="channel"),
            message_id=88,
        )
        bad_forwarded = make_message(42, 202, user_id=42, forward_origin=bad_origin)
        try:
            with patch.object(app, "MASS_REACTION_DELAY", 0.0):
                await dp.feed_update(bot, Update(update_id=1, message=forwarded))
                self.assertIn("Пересланный пост 77", session.methods[-1].text)
                self.assertIn("ботов: 2", session.methods[-1].text)
                task = controller.mass_task
                self.assertIsNotNone(task)
                await task
                await asyncio.sleep(0)
            self.assertIsNone(controller.mass_task)
            self.assertEqual([call["message_id"] for call in manager_fake.calls], [77])
            self.assertEqual([call["message_id"] for call in worker_fake.calls], [77])
            reports = [item["text"] for item in manager_fake.messages]
            self.assertEqual(len(reports), 3)
            self.assertTrue(all("✅" in text for text in reports[:2]))
            self.assertIn("ботов 2, успешно 2, ошибок 0", reports[-1])

            await dp.feed_update(bot, Update(update_id=2, message=bad_forwarded))
            self.assertIn("не входит", session.methods[-1].text)
            self.assertIsNone(controller.mass_task)
        finally:
            await bot.session.close()

    async def test_manager_commands_control_all_bots(self):
        chat_id = -1001234567890
        config = app.Config(
            tokens=(fake_token(1), fake_token(2)),
            owner_id=42,
            allowed_chat_ids=frozenset({chat_id}),
            reaction_weights=(),
        )
        controller = app.Controller(config)
        manager_bot_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        worker_bot_fake = FakeBot(titles={chat_id: "Тестовый канал"})
        manager_runtime = app.BotRuntime(manager_bot_fake, "manager", config, 1, 2, delays=(0, 0), controller=controller)
        worker_runtime = app.BotRuntime(worker_bot_fake, "worker", config, 2, 2, delays=(0, 0), controller=controller)
        manager_runtime.state = "работает"
        worker_runtime.state = "работает"
        controller.register(manager_runtime)
        controller.register(worker_runtime)

        manager_dp = app.build_dispatcher(manager_runtime)
        worker_dp = app.build_dispatcher(worker_runtime)
        manager_session = FakeSession()
        manager_bot = Bot(token=fake_token(1), session=manager_session)
        worker_session = FakeSession()
        worker_bot = Bot(token=fake_token(2), session=worker_session)

        async def send(dp, bot, update_id: int, text: str, user_id: int = 42) -> None:
            message = make_message(42, 100 + update_id, user_id=user_id, text=text)
            await dp.feed_update(bot, Update(update_id=update_id, message=message))

        try:
            await send(manager_dp, manager_bot, 1, "/pause")
            self.assertTrue(controller.paused)
            self.assertIn("приостановлены", manager_session.methods[-1].text)

            await send(manager_dp, manager_bot, 2, "/resume")
            self.assertFalse(controller.paused)
            self.assertIn("возобновлены", manager_session.methods[-1].text)

            await send(manager_dp, manager_bot, 3, "/status")
            status = manager_session.methods[-1].text
            self.assertIn("manager: работает", status)
            self.assertIn("Рабочих ботов: 1", status)
            self.assertIn("worker: работает", status)

            sent_before = len(manager_session.methods)
            await send(manager_dp, manager_bot, 4, "/pause", user_id=7)
            self.assertFalse(controller.paused)
            self.assertEqual(len(manager_session.methods), sent_before)

            await send(worker_dp, worker_bot, 5, "/pause")
            self.assertFalse(controller.paused)
            self.assertEqual(worker_session.methods, [])

            await send(manager_dp, manager_bot, 6, "/start")
            manager_start = manager_session.methods[-1].text
            self.assertIn("Управляющий бот.", manager_start)
            self.assertIn("Описание:", manager_start)
            self.assertNotIn("Предназначение", manager_start)
            self.assertNotIn("1 из 2", manager_start)
            self.assertIn("/help", manager_start)
            self.assertIn("/stats", manager_start)
            self.assertIn("/channels", manager_start)
            self.assertIn("/weights", manager_start)
            self.assertIn("/reactall", manager_start)
            self.assertIn("/stopreactall", manager_start)
            self.assertIn("/pause", manager_start)
            self.assertIn("/resume", manager_start)

            await send(manager_dp, manager_bot, 7, "/help")
            self.assertEqual(manager_session.methods[-1].text, manager_start)

            await send(manager_dp, manager_bot, 8, "/stats")
            manager_stats = manager_session.methods[-1].text
            self.assertIn("Статистика (реакции:", manager_stats)
            self.assertIn("Итого:", manager_stats)
            self.assertIn("manager: постов", manager_stats)
            self.assertIn("Рабочих ботов: 1", manager_stats)
            self.assertIn("worker: постов", manager_stats)

            await send(manager_dp, manager_bot, 9, "/channels")
            manager_channels = manager_session.methods[-1].text
            self.assertIn("Тестовый канал", manager_channels)
            self.assertIn(str(chat_id), manager_channels)
            self.assertIn("положительных реакций разрешено 32", manager_channels)

            await send(manager_dp, manager_bot, 10, "/weights")
            self.assertIn("равновероятны", manager_session.methods[-1].text)

            await send(manager_dp, manager_bot, 11, "/weights ❤️:90,🔥:5")
            self.assertEqual(controller.weights, (("❤", 90), ("🔥", 5)))
            self.assertIn("❤ - 90%", manager_session.methods[-1].text)

            await send(manager_dp, manager_bot, 12, "/weights ❤️:60,🔥:60")
            self.assertIn("Ошибка:", manager_session.methods[-1].text)
            self.assertEqual(controller.weights, (("❤", 90), ("🔥", 5)))

            await send(manager_dp, manager_bot, 13, "/weights reset")
            self.assertEqual(controller.weights, config.reaction_weights)
            self.assertIn("сброшены", manager_session.methods[-1].text)

            await send(manager_dp, manager_bot, 14, "/stopreactall")
            self.assertIn("Активной массовой реакции нет", manager_session.methods[-1].text)

            with patch.object(app, "MASS_REACTION_DELAY", 0.0):
                await send(manager_dp, manager_bot, 15, f"/reactall {chat_id} 50 51 ❤️")
                self.assertIn("Запускаю массовые реакции", manager_session.methods[-1].text)
                self.assertIn("ботов: 2", manager_session.methods[-1].text)
                task = controller.mass_task
                self.assertIsNotNone(task)
                await task
                await asyncio.sleep(0)

            self.assertIsNone(controller.mass_task)
            self.assertEqual([call["message_id"] for call in manager_bot_fake.calls], [50, 51])
            self.assertEqual([call["message_id"] for call in worker_bot_fake.calls], [50, 51])
            self.assertTrue(all(call["reaction"][0].emoji == "❤" for call in manager_bot_fake.calls + worker_bot_fake.calls))
            report_texts = [item["text"] for item in manager_bot_fake.messages]
            self.assertEqual(len(report_texts), 5)
            self.assertTrue(all("✅" in text for text in report_texts[:4]))
            self.assertIn("Массовая реакция завершена", report_texts[-1])
            self.assertIn("ботов 2, успешно 4, ошибок 0", report_texts[-1])

            await send(worker_dp, worker_bot, 16, "/start")
            worker_start = worker_session.methods[-1].text
            self.assertIn("Рабочий бот #1.", worker_start)
            self.assertIn("Описание:", worker_start)
            self.assertNotIn("1 из 2", worker_start)
            self.assertIn("положительную реакцию", worker_start)
            self.assertIn("/help", worker_start)
            self.assertIn("/status", worker_start)
            self.assertIn("/stats", worker_start)
            self.assertIn("/channels", worker_start)
            self.assertIn("/weights", worker_start)

            await send(worker_dp, worker_bot, 17, "/help")
            self.assertEqual(worker_session.methods[-1].text, worker_start)

            await send(worker_dp, worker_bot, 18, "/stats")
            worker_stats = worker_session.methods[-1].text
            self.assertIn("Постов получено: 0", worker_stats)
            self.assertIn("В очереди: 0", worker_stats)

            await send(worker_dp, worker_bot, 19, "/channels")
            worker_channels = worker_session.methods[-1].text
            self.assertIn("Тестовый канал", worker_channels)
            self.assertIn(str(chat_id), worker_channels)

            before_weights = controller.weights
            sent_before = len(worker_session.methods)
            await send(worker_dp, worker_bot, 20, "/weights ❤️:100")
            self.assertEqual(controller.weights, before_weights)
            self.assertEqual(len(worker_session.methods), sent_before)

            await send(manager_dp, manager_bot, 21, "/reactall -1009999999999 1 2 ❤️")
            self.assertIn("не входит", manager_session.methods[-1].text)
            await send(manager_dp, manager_bot, 22, f"/reactall {chat_id} 1 6000 ❤️")
            self.assertIn("Слишком большой", manager_session.methods[-1].text)
            await send(manager_dp, manager_bot, 23, f"/reactall {chat_id} 1 2 👎")
            self.assertIn("только стандартную положительную", manager_session.methods[-1].text)
        finally:
            await manager_bot.session.close()
            await worker_bot.session.close()


if __name__ == "__main__":
    unittest.main()
