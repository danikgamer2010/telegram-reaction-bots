import asyncio
import logging
import random
import sys
import unittest
from datetime import datetime, timezone

from unittest.mock import AsyncMock, patch

from aiogram import Bot
from aiogram.types import (
    Chat,
    ChatMemberLeft,
    ChatMemberMember,
    ChatMemberUpdated,
    Message,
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
        self.assertEqual(config.reactions, app.DEFAULT_REACTIONS)

    def test_custom_reactions_are_normalized(self):
        env = base_env() | {"REACTION_EMOJIS": "❤️, ✍️, 👍, 👍"}
        config = app.load_config(env)
        self.assertEqual(config.reactions, ("❤", "✍", "👍"))

    def test_invalid_emoji_rejected(self):
        env = base_env() | {"REACTION_EMOJIS": "👍,🦖"}
        with self.assertRaises(app.ConfigError):
            app.load_config(env)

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
) -> Message:
    user = User(id=user_id, is_bot=False, first_name="User") if user_id is not None else None
    return Message(
        message_id=message_id,
        date=datetime.now(timezone.utc),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=user,
        media_group_id=media_group_id,
    )


class FakeBot:
    def __init__(self):
        self.calls: list[dict] = []

    async def set_message_reaction(self, **kwargs):
        self.calls.append(kwargs)
        return True


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_owner_filter(self):
        owner_filter = app.OwnerOnly(42)
        self.assertTrue(await owner_filter(make_message(42, 1, user_id=42)))
        self.assertFalse(await owner_filter(make_message(42, 2, user_id=7)))
        self.assertFalse(await owner_filter(make_message(-100, 3, chat_type="channel")))

    async def test_channel_posts_album_and_allowed_chat(self):
        allowed_chat = -1001234567890
        config = app.Config(
            tokens=(fake_token(1),),
            owner_id=42,
            allowed_chat_ids=frozenset({allowed_chat}),
            reactions=("👍", "🔥"),
        )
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
        self.assertTrue(all(call["reaction"][0].emoji in config.reactions for call in fake_bot.calls))

    async def test_bot_leaves_only_disallowed_chats(self):
        allowed_chat = -1001234567890
        disallowed_chat = -1007777777777
        config = app.Config(
            tokens=(fake_token(1),),
            owner_id=42,
            allowed_chat_ids=frozenset({allowed_chat}),
            reactions=("👍",),
        )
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


if __name__ == "__main__":
    unittest.main()
