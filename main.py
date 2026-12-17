import asyncio
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramUnauthorizedError,
)
from aiogram.filters import Command, Filter
from aiogram.types import ChatMemberUpdated, ErrorEvent, Message, ReactionTypeEmoji
from dotenv import load_dotenv

MIN_DELAY = 5.0
MAX_DELAY = 300.0
ALBUM_TTL = 3600.0
ALLOWED_UPDATES = ["channel_post", "my_chat_member", "message"]

# Официальный список ReactionTypeEmoji из Telegram Bot API.
DEFAULT_REACTIONS = (
    "❤", "👍", "👎", "🔥", "🥰", "👏", "😁", "🤔", "🤯", "😱", "🤬", "😢",
    "🎉", "🤩", "🤮", "💩", "🙏", "👌", "🕊", "🤡", "🥱", "🥴", "😍", "🐳",
    "❤‍🔥", "🌚", "🌭", "💯", "🤣", "⚡", "🍌", "🏆", "💔", "🤨", "😐", "🍓",
    "🍾", "💋", "🖕", "😈", "😴", "😭", "🤓", "👻", "👨‍💻", "👀", "🎃", "🙈",
    "😇", "😨", "🤝", "✍", "🤗", "🫡", "🎅", "🎄", "☃", "💅", "🤪", "🗿",
    "🆒", "💘", "🙉", "🦄", "😘", "💊", "🙊", "😎", "👾", "🤷‍♂", "🤷", "🤷‍♀",
    "😡",
)
REACTION_SET = frozenset(DEFAULT_REACTIONS)

TOKEN_RE = re.compile(r"\d{5,}:[A-Za-z0-9_-]{20,}")
TOKEN_FORMAT_RE = re.compile(r"^\d+:[A-Za-z0-9_-]{20,}$")

log = logging.getLogger("reaction_bots")


class ConfigError(ValueError):
    pass


def normalize_emoji(value: str) -> str:
    return value.strip().replace("\ufe0f", "")


@dataclass(frozen=True)
class Config:
    tokens: tuple[str, ...]
    owner_id: int
    allowed_chat_ids: frozenset[int]
    reactions: tuple[str, ...]


def _parse_int_list(raw: str, name: str) -> frozenset[int]:
    result = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            result.add(int(part))
        except ValueError:
            raise ConfigError(f"{name}: {part!r} не является целым числом") from None
    if not result:
        raise ConfigError(f"{name}: укажите хотя бы один ID")
    return frozenset(result)


def load_config(env=None) -> Config:
    env = os.environ if env is None else env

    tokens = tuple(part.strip() for part in env.get("BOT_TOKENS", "").split(",") if part.strip())
    if not tokens:
        raise ConfigError("BOT_TOKENS: укажите хотя бы один токен")
    for number, token in enumerate(tokens, 1):
        if not TOKEN_FORMAT_RE.match(token):
            raise ConfigError(f"BOT_TOKENS: элемент #{number} не похож на токен Telegram")
    if len(set(tokens)) != len(tokens):
        raise ConfigError("BOT_TOKENS: токены не должны повторяться")

    owner_raw = env.get("OWNER_ID", "").strip()
    try:
        owner_id = int(owner_raw)
    except ValueError:
        raise ConfigError("OWNER_ID: укажите целое число") from None

    allowed_chat_ids = _parse_int_list(env.get("ALLOWED_CHAT_IDS", ""), "ALLOWED_CHAT_IDS")

    raw_reactions = env.get("REACTION_EMOJIS", "").strip()
    if raw_reactions:
        reactions = []
        for part in raw_reactions.split(","):
            emoji = normalize_emoji(part)
            if not emoji:
                continue
            if emoji not in REACTION_SET:
                raise ConfigError(
                    f"REACTION_EMOJIS: {part.strip()!r} не входит в список стандартных реакций Telegram"
                )
            if emoji not in reactions:
                reactions.append(emoji)
        if not reactions:
            raise ConfigError("REACTION_EMOJIS: список пуст")
        reactions_tuple = tuple(reactions)
    else:
        reactions_tuple = DEFAULT_REACTIONS

    return Config(
        tokens=tokens,
        owner_id=owner_id,
        allowed_chat_ids=allowed_chat_ids,
        reactions=reactions_tuple,
    )


class AlbumDedup:
    """Помнит media_group_id, чтобы на альбом поставить одну реакцию."""

    def __init__(self, ttl: float = ALBUM_TTL):
        self.ttl = ttl
        self._seen: dict[tuple[int, str], float] = {}

    def is_first(self, chat_id: int, media_group_id: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        cutoff = now - self.ttl
        for key, seen_at in list(self._seen.items()):
            if seen_at < cutoff:
                del self._seen[key]
        key = (chat_id, media_group_id)
        if key in self._seen:
            return False
        self._seen[key] = now
        return True


class OwnerOnly(Filter):
    def __init__(self, owner_id: int):
        self.owner_id = owner_id

    async def __call__(self, message: Message) -> bool:
        return message.from_user is not None and message.from_user.id == self.owner_id


async def react_later(bot: Bot, chat_id: int, message_id: int, emoji: str, delay: float, label: str) -> None:
    await asyncio.sleep(delay)
    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            await bot.set_message_reaction(
                chat_id=chat_id,
                message_id=message_id,
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
        except TelegramRetryAfter as e:
            if attempt == attempts:
                log.warning("%s: Telegram просит подождать %s с, попытки исчерпаны", label, e.retry_after)
                return
            wait = e.retry_after + random.uniform(0.5, 1.5)
            log.warning("%s: лимит Telegram, повтор через %.1f с", label, wait)
            await asyncio.sleep(wait)
        except (TelegramBadRequest, TelegramForbiddenError) as e:
            log.warning("%s: не удалось поставить реакцию на %s/%s: %s", label, chat_id, message_id, e)
            return
        except TelegramNetworkError as e:
            if attempt == attempts:
                log.warning("%s: сеть недоступна, реакция на %s/%s пропущена: %s", label, chat_id, message_id, e)
                return
            await asyncio.sleep(2 * attempt)
        except asyncio.CancelledError:
            raise
        except TelegramAPIError as e:
            log.warning("%s: ошибка Telegram при реакции на %s/%s: %s", label, chat_id, message_id, e)
            return
        except Exception:
            log.exception("%s: неожиданная ошибка при реакции на %s/%s", label, chat_id, message_id)
            return
        else:
            log.info("%s: реакция %s на сообщение %s в чате %s (задержка %.1f с)", label, emoji, message_id, chat_id, delay)
            return


class BotRuntime:
    def __init__(self, bot, label: str, config: Config, index: int, total: int,
                 delays: tuple[float, float] = (MIN_DELAY, MAX_DELAY), rng: random.Random | None = None):
        self.bot = bot
        self.label = label
        self.config = config
        self.index = index
        self.total = total
        self.delays = delays
        self.rng = rng if rng is not None else random.Random()
        self.pending: set[asyncio.Task] = set()
        self.albums = AlbumDedup()

    def schedule_reaction(self, chat_id: int, message_id: int) -> asyncio.Task:
        delay = self.rng.uniform(*self.delays)
        emoji = self.rng.choice(self.config.reactions)
        task = asyncio.create_task(react_later(self.bot, chat_id, message_id, emoji, delay, self.label))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        log.debug("%s: реакция %s на %s/%s запланирована через %.1f с", self.label, emoji, chat_id, message_id, delay)
        return task


def status_text(runtime: BotRuntime) -> str:
    config = runtime.config
    chats = ", ".join(str(chat_id) for chat_id in sorted(config.allowed_chat_ids))
    return "\n".join([
        f"{runtime.label}: в работе (бот {runtime.index} из {runtime.total})",
        f"Разрешённые чаты: {chats}",
        f"Реакций в списке: {len(config.reactions)}",
        f"Задержка: {runtime.delays[0]:g}-{runtime.delays[1]:g} с",
        f"Ожидают реакции: {len(runtime.pending)}",
    ])


def build_dispatcher(runtime: BotRuntime) -> Dispatcher:
    config = runtime.config
    dp = Dispatcher()
    dp.message.filter(OwnerOnly(config.owner_id))

    async def on_channel_post(message: Message) -> None:
        if message.chat.id not in config.allowed_chat_ids:
            return
        if message.media_group_id and not runtime.albums.is_first(message.chat.id, message.media_group_id):
            return
        runtime.schedule_reaction(message.chat.id, message.message_id)

    async def on_my_chat_member(event: ChatMemberUpdated, bot: Bot) -> None:
        chat_id = event.chat.id
        if chat_id in config.allowed_chat_ids:
            log.info("%s: статус в разрешённом чате %s: %s", runtime.label, chat_id, event.new_chat_member.status)
            return
        if event.chat.type == "private":
            return
        if event.new_chat_member.status in {"member", "administrator", "restricted"}:
            try:
                await bot.leave_chat(chat_id)
            except TelegramAPIError as e:
                log.warning("%s: не удалось выйти из чужого чата %s: %s", runtime.label, chat_id, e)
            else:
                log.info("%s: вышел из чужого чата %s", runtime.label, chat_id)

    async def cmd_start(message: Message) -> None:
        await message.answer(
            f"Бот #{runtime.index} из {runtime.total} на связи.\n"
            "Ставлю случайную реакцию на каждый новый пост в разрешённых каналах.\n"
            "Команда /status покажет настройки."
        )

    async def cmd_status(message: Message) -> None:
        await message.answer(status_text(runtime))

    async def on_error(event: ErrorEvent) -> bool:
        log.error("%s: ошибка обработки обновления: %s", runtime.label, event.exception, exc_info=event.exception)
        return True

    dp.channel_post.register(on_channel_post)
    dp.my_chat_member.register(on_my_chat_member)
    dp.message.register(cmd_start, Command("start"))
    dp.message.register(cmd_status, Command("status"))
    dp.errors.register(on_error)
    return dp


async def run_one_bot(index: int, token: str, config: Config, total: int) -> None:
    bot = Bot(token=token)
    runtime = BotRuntime(bot, f"bot#{index} (id {token.split(':', 1)[0]})", config, index, total)
    dp = build_dispatcher(runtime)
    try:
        me = await bot.get_me()
        runtime.label = f"bot#{index} @{me.username} (id {me.id})"
        await bot.delete_webhook(drop_pending_updates=True)
        log.info("%s: запущен", runtime.label)
        await dp.start_polling(
            bot,
            allowed_updates=ALLOWED_UPDATES,
            handle_signals=False,
            close_bot_session=False,
        )
    finally:
        pending = list(runtime.pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await bot.session.close()


async def supervise_bot(index: int, token: str, config: Config, total: int) -> None:
    label = f"bot#{index} (id {token.split(':', 1)[0]})"
    delay = 2.0
    while True:
        started = time.monotonic()
        try:
            await run_one_bot(index, token, config, total)
        except asyncio.CancelledError:
            raise
        except TelegramUnauthorizedError:
            log.error("%s: Telegram отклонил токен, бот остановлен", label)
            return
        except Exception as e:
            if time.monotonic() - started > 60:
                delay = 2.0
            log.warning("%s: сбой polling: %s; перезапуск через %.0f с", label, e, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
        else:
            log.info("%s: polling остановлен", label)
            return


async def run_all(config: Config) -> None:
    total = len(config.tokens)
    await asyncio.gather(*(supervise_bot(i, token, config, total) for i, token in enumerate(config.tokens, 1)))


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return TOKEN_RE.sub("<token>", super().format(record))


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)


def main() -> None:
    setup_logging()
    env_path = Path(__file__).resolve().with_name(".env")
    if not env_path.is_file():
        raise SystemExit("Файл .env не найден. Скопируйте .env.example в .env и заполните его.")
    load_dotenv(env_path)
    try:
        config = load_config()
    except ConfigError as e:
        raise SystemExit(f"Ошибка конфигурации: {e}")
    log.info(
        "Запуск ботов: %d; разрешённых чатов: %d; реакций: %d; задержка %.0f-%.0f с",
        len(config.tokens), len(config.allowed_chat_ids), len(config.reactions), MIN_DELAY, MAX_DELAY,
    )
    try:
        asyncio.run(run_all(config))
    except KeyboardInterrupt:
        log.info("Остановлено")


if __name__ == "__main__":
    main()
