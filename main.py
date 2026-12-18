import asyncio
import logging
import os
import random
import re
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
from aiogram.types import ChatMemberUpdated, ErrorEvent, Message, MessageOriginChannel, ReactionTypeEmoji
from dotenv import load_dotenv

MIN_DELAY = 5.0
MAX_DELAY = 300.0
ALBUM_TTL = 3600.0
REACTIONS_CACHE_TTL = 3600.0
MASS_REACTION_DELAY = 10.0
MAX_MASS_REACTIONS = 5000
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
# Белый список положительных реакций: боты никогда не ставят негативные и спорные.
POSITIVE_REACTIONS = (
    "❤", "❤‍🔥", "👍", "👌", "🔥", "🥰", "👏", "😁", "🎉", "🤩",
    "🙏", "😍", "💯", "🤣", "🏆", "🍾", "😇", "🤝", "🤗", "🫡",
    "💘", "😘", "😎", "🦄", "🐳", "🍓", "💋", "🎄", "🎅", "⚡",
    "🤓", "🆒",
)
POSITIVE_SET = frozenset(POSITIVE_REACTIONS)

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
    reaction_weights: tuple[tuple[str, int], ...]


@dataclass
class ChannelStats:
    posts: int = 0
    scheduled: int = 0
    sent: int = 0
    failed: int = 0
    skipped: int = 0


class BotStats:
    def __init__(self, channel_ids):
        self.started_at = time.monotonic()
        self.channels: dict[int, ChannelStats] = {chat_id: ChannelStats() for chat_id in channel_ids}

    def for_chat(self, chat_id: int) -> ChannelStats:
        return self.channels.setdefault(chat_id, ChannelStats())

    def totals(self) -> dict[str, int]:
        keys = ("posts", "scheduled", "sent", "failed", "skipped")
        return {key: sum(getattr(stats, key) for stats in self.channels.values()) for key in keys}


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


def parse_reaction_weights(raw: str) -> tuple[tuple[str, int], ...]:
    raw = raw.strip()
    if not raw:
        return ()
    weights: dict[str, int] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        emoji_raw, sep, weight_raw = part.rpartition(":")
        if not sep:
            raise ConfigError("REACTION_WEIGHTS: ожидается формат эмодзи:вес, например ❤️:90")
        emoji = normalize_emoji(emoji_raw)
        if emoji not in POSITIVE_SET:
            raise ConfigError(
                f"REACTION_WEIGHTS: {emoji_raw.strip()!r} не входит в список положительных стандартных реакций"
            )
        try:
            weight = int(weight_raw.strip())
        except ValueError:
            raise ConfigError(f"REACTION_WEIGHTS: вес для {emoji!r} должен быть целым числом") from None
        if weight <= 0:
            raise ConfigError(f"REACTION_WEIGHTS: вес для {emoji!r} должен быть больше нуля")
        if emoji in weights:
            raise ConfigError(f"REACTION_WEIGHTS: реакция {emoji!r} указана дважды")
        weights[emoji] = weight
    if not weights:
        raise ConfigError("REACTION_WEIGHTS: список пуст")
    if sum(weights.values()) > 100:
        raise ConfigError("REACTION_WEIGHTS: сумма весов не должна превышать 100")
    return tuple(weights.items())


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
    reaction_weights = parse_reaction_weights(env.get("REACTION_WEIGHTS", ""))

    return Config(
        tokens=tokens,
        owner_id=owner_id,
        allowed_chat_ids=allowed_chat_ids,
        reaction_weights=reaction_weights,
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


class ChannelReactions:
    """Кеширует название канала и разрешённые положительные реакции."""

    def __init__(self, ttl: float = REACTIONS_CACHE_TTL):
        self.ttl = ttl
        self._cache: dict[int, tuple[tuple[str, ...], str, float]] = {}
        self._lock = asyncio.Lock()

    async def _info(self, bot: Bot, chat_id: int) -> tuple[tuple[str, ...], str] | None:
        cached = self._cache.get(chat_id)
        if cached and time.monotonic() - cached[2] < self.ttl:
            return cached[0], cached[1]
        async with self._lock:
            cached = self._cache.get(chat_id)
            if cached and time.monotonic() - cached[2] < self.ttl:
                return cached[0], cached[1]
            try:
                chat = await bot.get_chat(chat_id)
            except TelegramAPIError as e:
                log.warning("Не удалось получить данные чата %s: %s", chat_id, e)
                return None
            title = getattr(chat, "title", None) or f"Канал {chat_id}"
            available = getattr(chat, "available_reactions", None)
            if available is None:
                allowed = POSITIVE_REACTIONS
            else:
                allowed_set = set()
                for reaction in available:
                    if isinstance(reaction, ReactionTypeEmoji):
                        emoji = normalize_emoji(reaction.emoji)
                        if emoji in POSITIVE_SET:
                            allowed_set.add(emoji)
                allowed = tuple(emoji for emoji in POSITIVE_REACTIONS if emoji in allowed_set)
            self._cache[chat_id] = (allowed, title, time.monotonic())
            return allowed, title

    async def allowed(self, bot: Bot, chat_id: int) -> tuple[str, ...] | None:
        info = await self._info(bot, chat_id)
        return None if info is None else info[0]

    async def channel_info(self, bot: Bot, chat_id: int) -> tuple[tuple[str, ...], str] | None:
        return await self._info(bot, chat_id)


def pick_reaction(candidates, weights, rng) -> str | None:
    """Выбирает реакцию: веса из REACTION_WEIGHTS, остаток делится между остальными."""
    if not candidates:
        return None
    weight_map = dict(weights)
    weighted = [(emoji, weight_map[emoji]) for emoji in candidates if weight_map.get(emoji, 0) > 0]
    if not weighted:
        return rng.choice(candidates)
    others = [emoji for emoji in candidates if emoji not in weight_map]
    choice_emoji = [emoji for emoji, _ in weighted]
    choice_weights = [float(weight) for _, weight in weighted]
    remaining = 100.0 - sum(choice_weights)
    if others and remaining > 0:
        shared = remaining / len(others)
        choice_emoji += others
        choice_weights += [shared] * len(others)
    return rng.choices(choice_emoji, weights=choice_weights, k=1)[0]


class OwnerOnly(Filter):
    def __init__(self, owner_id: int):
        self.owner_id = owner_id

    async def __call__(self, message: Message) -> bool:
        return message.from_user is not None and message.from_user.id == self.owner_id


def forwarded_channel_post(message: Message) -> tuple[int, int] | None:
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        if isinstance(origin, MessageOriginChannel) or getattr(origin, "type", None) == "channel":
            chat = getattr(origin, "chat", None)
            message_id = getattr(origin, "message_id", None)
            if chat is not None and message_id is not None:
                return chat.id, message_id
        return None
    chat = getattr(message, "forward_from_chat", None)
    message_id = getattr(message, "forward_from_message_id", None)
    if chat is not None and message_id is not None:
        return chat.id, message_id
    return None


class ForwardedChannelPost(Filter):
    async def __call__(self, message: Message) -> bool:
        return forwarded_channel_post(message) is not None


async def react_later(runtime, chat_id: int, message_id: int, emoji: str, delay: float) -> None:
    await asyncio.sleep(delay)
    label = runtime.label
    stats = runtime.stats.for_chat(chat_id)
    if runtime.controller.paused:
        stats.skipped += 1
        log.info("%s: реакции на паузе, пропускаю %s для %s/%s", label, emoji, chat_id, message_id)
        return
    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            await runtime.bot.set_message_reaction(
                chat_id=chat_id,
                message_id=message_id,
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
        except TelegramRetryAfter as e:
            if attempt == attempts:
                stats.failed += 1
                log.warning("%s: Telegram просит подождать %s с, попытки исчерпаны", label, e.retry_after)
                return
            wait = e.retry_after + random.uniform(0.5, 1.5)
            log.warning("%s: лимит Telegram, повтор через %.1f с", label, wait)
            await asyncio.sleep(wait)
        except (TelegramBadRequest, TelegramForbiddenError) as e:
            stats.failed += 1
            log.warning("%s: не удалось поставить реакцию на %s/%s: %s", label, chat_id, message_id, e)
            return
        except TelegramNetworkError as e:
            if attempt == attempts:
                stats.failed += 1
                log.warning("%s: сеть недоступна, реакция на %s/%s пропущена: %s", label, chat_id, message_id, e)
                return
            await asyncio.sleep(2 * attempt)
        except asyncio.CancelledError:
            raise
        except TelegramAPIError as e:
            stats.failed += 1
            log.warning("%s: ошибка Telegram при реакции на %s/%s: %s", label, chat_id, message_id, e)
            return
        except Exception:
            stats.failed += 1
            log.exception("%s: неожиданная ошибка при реакции на %s/%s", label, chat_id, message_id)
            return
        else:
            stats.sent += 1
            log.info("%s: реакция %s на сообщение %s в чате %s (задержка %.1f с)", label, emoji, message_id, chat_id, delay)
            return


class BotRuntime:
    def __init__(self, bot, label: str, config: Config, index: int, total: int, *,
                 delays: tuple[float, float] = (MIN_DELAY, MAX_DELAY), rng: random.Random | None = None,
                 controller=None):
        self.bot = bot
        self.label = label
        self.config = config
        self.index = index
        self.total = total
        self.delays = delays
        self.rng = rng if rng is not None else random.Random()
        self.controller = controller if controller is not None else Controller(config)
        self.is_manager = index == 1
        self.title = bot_title(index)
        self.state = "запуск"
        self.pending: set[asyncio.Task] = set()
        self.albums = AlbumDedup()
        self.channels = ChannelReactions()
        self.stats = BotStats(config.allowed_chat_ids)

    async def choose_emoji(self, chat_id: int) -> str | None:
        allowed = await self.channels.allowed(self.bot, chat_id)
        if allowed is None:
            log.warning("%s: не удалось узнать разрешённые реакции чата %s, реакция пропущена", self.label, chat_id)
            return None
        if not allowed:
            log.warning("%s: в чате %s нет разрешённых положительных реакций", self.label, chat_id)
            return None
        return pick_reaction(allowed, self.controller.weights, self.rng)

    def schedule_reaction(self, chat_id: int, message_id: int, emoji: str) -> asyncio.Task:
        delay = self.rng.uniform(*self.delays)
        self.stats.for_chat(chat_id).scheduled += 1
        task = asyncio.create_task(react_later(self, chat_id, message_id, emoji, delay))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        log.debug("%s: реакция %s на %s/%s запланирована через %.1f с", self.label, emoji, chat_id, message_id, delay)
        return task


def bot_title(index: int) -> str:
    if index == 1:
        return "Управляющий бот"
    return f"Рабочий бот #{index - 1}"


class Controller:
    """Общее состояние всех ботов: пауза, приоритеты, массовые реакции и сводный статус."""

    def __init__(self, config: Config):
        self.config = config
        self.paused = False
        self.runtimes: dict[int, BotRuntime] = {}
        self.weights = config.reaction_weights
        self.mass_task: asyncio.Task | None = None

    def register(self, runtime: BotRuntime) -> None:
        self.runtimes[runtime.index] = runtime

    def mass_running(self) -> bool:
        return self.mass_task is not None and not self.mass_task.done()

    def start_mass(self, task: asyncio.Task) -> None:
        self.mass_task = task

        def clear(done_task: asyncio.Task) -> None:
            if self.mass_task is done_task:
                self.mass_task = None
            if not done_task.cancelled():
                error = done_task.exception()
                if error is not None:
                    log.error("Массовая реакция завершилась с ошибкой: %s", error, exc_info=error)

        task.add_done_callback(clear)

    def status_text(self) -> str:
        manager = self.runtimes.get(1)
        workers = [runtime for index, runtime in sorted(self.runtimes.items()) if not runtime.is_manager]
        lines = [f"Реакции: {'на паузе' if self.paused else 'включены'}"]
        if manager is not None:
            lines.append(f"{manager.label}: {manager.state}, ожидают: {len(manager.pending)}")
        lines.append(f"Рабочих ботов: {len(workers)}")
        for worker in workers:
            lines.append(f"{worker.label}: {worker.state}, ожидают: {len(worker.pending)}")
        if self.mass_running():
            lines.append("Массовая реакция: выполняется (/stopreactall - остановить)")
        lines.append("Разрешённые чаты: " + ", ".join(str(chat_id) for chat_id in sorted(self.config.allowed_chat_ids)))
        return "\n".join(lines)


def format_uptime(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days} д {hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def status_text(runtime: BotRuntime) -> str:
    config = runtime.config
    chats = ", ".join(str(chat_id) for chat_id in sorted(config.allowed_chat_ids))
    weights_list = runtime.controller.weights
    if weights_list:
        weights = ", ".join(f"{emoji} {weight}%" for emoji, weight in weights_list)
    else:
        weights = "равномерно"
    return "\n".join([
        f"{runtime.label}: {runtime.state}",
        f"Реакции: {'на паузе' if runtime.controller.paused else 'включены'}",
        f"Разрешённые чаты: {chats}",
        f"Положительных реакций в списке: {len(POSITIVE_REACTIONS)}",
        f"Приоритеты: {weights}",
        f"Задержка: {runtime.delays[0]:g}-{runtime.delays[1]:g} с",
        f"Ожидают реакции: {len(runtime.pending)}",
    ])


def stats_text(runtime: BotRuntime) -> str:
    totals = runtime.stats.totals()
    return "\n".join([
        f"{runtime.label}: статистика",
        f"Время работы: {format_uptime(time.monotonic() - runtime.stats.started_at)}",
        f"Реакции: {'на паузе' if runtime.controller.paused else 'включены'}",
        f"Постов получено: {totals['posts']}",
        f"Реакций запланировано: {totals['scheduled']}",
        f"Реакций поставлено: {totals['sent']}",
        f"Ошибок: {totals['failed']}",
        f"Пропущено: {totals['skipped']}",
        f"В очереди: {len(runtime.pending)}",
    ])


def controller_stats_text(controller: Controller) -> str:
    manager = controller.runtimes.get(1)
    workers = [runtime for index, runtime in sorted(controller.runtimes.items()) if not runtime.is_manager]
    lines = [f"Статистика (реакции: {'на паузе' if controller.paused else 'включены'}):"]
    total = {"posts": 0, "scheduled": 0, "sent": 0, "failed": 0, "skipped": 0}
    pending_total = 0

    def add_runtime(prefix: str, runtime: BotRuntime) -> None:
        nonlocal pending_total
        totals = runtime.stats.totals()
        for key in total:
            total[key] += totals[key]
        pending_total += len(runtime.pending)
        lines.append(
            f"{prefix}: постов {totals['posts']}, реакций {totals['sent']}, "
            f"ошибок {totals['failed']}, пропущено {totals['skipped']}, в очереди {len(runtime.pending)}"
        )

    if manager is not None:
        add_runtime(manager.label, manager)
    lines.append(f"Рабочих ботов: {len(workers)}")
    for worker in workers:
        add_runtime(worker.label, worker)
    lines.append(
        f"Итого: постов {total['posts']}, реакций {total['sent']}, ошибок {total['failed']}, "
        f"пропущено {total['skipped']}, в очереди {pending_total}"
    )
    return "\n".join(lines)


def weights_text(controller: Controller) -> str:
    lines = ["Приоритеты реакций:"]
    if controller.weights:
        for emoji, weight in controller.weights:
            lines.append(f"{emoji} - {weight}%")
        remaining = 100 - sum(weight for _, weight in controller.weights)
        if remaining > 0:
            lines.append(f"Остальные разрешённые положительные реакции - {remaining}% суммарно")
    else:
        lines.append("не заданы, все разрешённые положительные реакции равновероятны")
    lines.append("Изменить: /weights ❤️:90,🔥:5")
    lines.append("Сбросить к значениям из .env: /weights reset")
    return "\n".join(lines)


def help_text(runtime: BotRuntime) -> str:
    if runtime.is_manager:
        return "\n".join([
            "Управляющий бот.",
            "Описание: ставит положительные реакции на новые посты в разрешённых каналах и управляет всеми ботами процесса.",
            "Команды:",
            "/start - описание бота и эта справка",
            "/help - эта справка",
            "/status - сводка по всем ботам, паузе и ожидающим реакциям",
            "/stats - статистика по всем ботам",
            "/channels - каналы, в которых работают боты, и статистика по ним",
            "/weights - показать приоритеты реакций; /weights ❤️:90,🔥:5 - установить; /weights reset - сбросить к .env",
            "/reactall <chat_id> <from_id> <to_id> [эмодзи] - реакции от всех доступных ботов на диапазон постов с задержкой 10 с и отчётом по каждой реакции",
            "/stopreactall - остановить массовую реакцию",
            "/pause - приостановить реакции всех ботов",
            "/resume - возобновить реакции всех ботов",
            "Также можно переслать пост из разрешённого канала управляющему боту - все доступные боты поставят на него реакции по очереди.",
            "Команды работают только для OWNER_ID.",
        ])
    return "\n".join([
        f"Рабочий бот #{runtime.index - 1}.",
        "Описание: ставит случайную положительную реакцию из разрешённых в канале на каждый новый пост с задержкой 5-300 секунд; на альбом ставит одну реакцию.",
        "Команды:",
        "/start - описание бота и эта справка",
        "/help - эта справка",
        "/status - состояние и настройки этого бота",
        "/stats - статистика этого бота",
        "/channels - каналы, в которых работает этот бот, и статистика по ним",
        "Приоритеты, массовые реакции и пауза: через управляющего бота (/weights, /reactall, /pause, /resume).",
        "Команды работают только для OWNER_ID.",
    ])


async def send_owner_report(bot, owner_id: int, text: str) -> None:
    safe_text = TOKEN_RE.sub("<token>", text)
    try:
        await bot.send_message(chat_id=owner_id, text=safe_text)
    except TelegramRetryAfter as e:
        await asyncio.sleep(e.retry_after + 1.0)
        try:
            await bot.send_message(chat_id=owner_id, text=safe_text)
        except TelegramAPIError as err:
            log.warning("Не удалось отправить отчёт владельцу: %s", err)
    except TelegramAPIError as e:
        log.warning("Не удалось отправить отчёт владельцу: %s", e)


async def mass_set_reaction(runtime: BotRuntime, chat_id: int, message_id: int, emoji: str) -> tuple[str | None, str | None]:
    error = None
    abort_reason = None
    for attempt in range(1, 4):
        try:
            await runtime.bot.set_message_reaction(
                chat_id=chat_id,
                message_id=message_id,
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
        except TelegramRetryAfter as e:
            if attempt == 3:
                error = f"Telegram просит подождать {e.retry_after} с"
                break
            await asyncio.sleep(e.retry_after + 1.0)
        except TelegramForbiddenError as e:
            error = str(e)
            abort_reason = f"нет доступа к каналу: {e}"
            break
        except TelegramUnauthorizedError as e:
            error = str(e)
            abort_reason = f"токен отклонён: {e}"
            break
        except TelegramNetworkError as e:
            if attempt == 3:
                error = str(e)
                break
            await asyncio.sleep(2 * attempt)
        except TelegramBadRequest as e:
            error = str(e)
            break
        except TelegramAPIError as e:
            error = str(e)
            break
        else:
            return None, None
    return error, abort_reason


async def run_mass_reactions(executors, chat_id: int, from_id: int, to_id: int,
                             emoji_override: str | None, title: str, report_bot=None) -> None:
    if not executors:
        return
    executors = list(executors)
    owner_id = executors[0][0].config.owner_id
    report_bot = report_bot or executors[0][0].bot
    initial_bots = len(executors)
    total_posts = to_id - from_id + 1
    sent = 0
    failed = 0
    aborted = False
    try:
        for pos, message_id in enumerate(range(from_id, to_id + 1), 1):
            index = 0
            while index < len(executors):
                runtime, allowed = executors[index]
                while runtime.controller.paused:
                    await asyncio.sleep(1.0)
                if emoji_override:
                    emoji = emoji_override
                else:
                    emoji = pick_reaction(allowed, runtime.controller.weights, runtime.rng) or allowed[0]
                error, abort_reason = await mass_set_reaction(runtime, chat_id, message_id, emoji)
                stats = runtime.stats.for_chat(chat_id)
                if error is None:
                    stats.sent += 1
                    sent += 1
                    report = (
                        f"Пост {message_id} ({pos}/{total_posts}) в {title} ({chat_id}) | "
                        f"{runtime.title}: ✅ реакция {emoji}"
                    )
                else:
                    stats.failed += 1
                    failed += 1
                    clean_error = TOKEN_RE.sub("<token>", error)[:300]
                    report = (
                        f"Пост {message_id} ({pos}/{total_posts}) в {title} ({chat_id}) | "
                        f"{runtime.title}: ❌ {clean_error}"
                    )
                log.info("Массовая реакция: %s", report)
                await send_owner_report(report_bot, owner_id, report)
                if abort_reason is not None:
                    await send_owner_report(
                        report_bot, owner_id,
                        f"{runtime.title} отключён от массовой реакции: {abort_reason}",
                    )
                    executors.pop(index)
                else:
                    index += 1
                if pos < total_posts or index < len(executors):
                    await asyncio.sleep(MASS_REACTION_DELAY)
            if not executors:
                aborted = True
                break
        if not aborted:
            await send_owner_report(
                report_bot, owner_id,
                f"Массовая реакция завершена: посты {from_id}-{to_id}, ботов {initial_bots}, "
                f"успешно {sent}, ошибок {failed}",
            )
    except asyncio.CancelledError:
        log.info("Массовая реакция остановлена пользователем")
        raise
    except Exception as e:
        log.exception("Массовая реакция прервана неожиданной ошибкой")
        await send_owner_report(report_bot, owner_id, f"Массовая реакция прервана ошибкой: {e}")


async def collect_mass_executors(runtime: BotRuntime, chat_id: int, emoji_override: str | None = None):
    available: list[tuple[BotRuntime, tuple[str, ...]]] = []
    channel_found = False
    title = ""
    candidates = [runtime] + [rt for idx, rt in sorted(runtime.controller.runtimes.items()) if rt is not runtime]
    for candidate in candidates:
        info = await candidate.channels.channel_info(candidate.bot, chat_id)
        if info is None:
            continue
        channel_found = True
        allowed_for_bot, candidate_title = info
        title = title or candidate_title
        if not allowed_for_bot:
            continue
        if emoji_override is not None and emoji_override not in allowed_for_bot:
            continue
        available.append((candidate, allowed_for_bot))
    if available:
        return available, title, None
    if channel_found and emoji_override is not None:
        return [], title, f"Реакция {emoji_override} не разрешена в канале {title} ({chat_id})."
    if channel_found:
        return [], title, f"В канале {title} ({chat_id}) нет разрешённых положительных реакций."
    return [], "", "Ни один бот не видит канал. Проверьте, что боты добавлены администраторами в канал."


def build_dispatcher(runtime: BotRuntime) -> Dispatcher:
    config = runtime.config
    dp = Dispatcher()
    dp.message.filter(OwnerOnly(config.owner_id))

    async def on_channel_post(message: Message) -> None:
        if message.chat.id not in config.allowed_chat_ids:
            return
        stats = runtime.stats.for_chat(message.chat.id)
        stats.posts += 1
        if runtime.controller.paused:
            stats.skipped += 1
            return
        if message.media_group_id and not runtime.albums.is_first(message.chat.id, message.media_group_id):
            stats.skipped += 1
            return
        emoji = await runtime.choose_emoji(message.chat.id)
        if emoji is None:
            stats.skipped += 1
            return
        runtime.schedule_reaction(message.chat.id, message.message_id, emoji)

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

    async def cmd_help(message: Message) -> None:
        await message.answer(help_text(runtime))

    async def cmd_status(message: Message) -> None:
        if runtime.is_manager:
            await message.answer(runtime.controller.status_text())
        else:
            await message.answer(status_text(runtime))

    async def cmd_stats(message: Message) -> None:
        if runtime.is_manager:
            await message.answer(controller_stats_text(runtime.controller))
        else:
            await message.answer(stats_text(runtime))

    async def cmd_channels(message: Message) -> None:
        lines = [f"Каналы бота {runtime.label}:"]
        for chat_id in sorted(config.allowed_chat_ids):
            info = await runtime.channels.channel_info(runtime.bot, chat_id)
            if info is None and runtime.is_manager:
                for index, candidate in sorted(runtime.controller.runtimes.items()):
                    if candidate is runtime:
                        continue
                    info = await candidate.channels.channel_info(candidate.bot, chat_id)
                    if info is not None:
                        break
            stats = runtime.stats.for_chat(chat_id)
            if info is None:
                lines.append(
                    f"- {chat_id}: данные канала недоступны; постов {stats.posts}, реакций {stats.sent}, "
                    f"ошибок {stats.failed}, пропущено {stats.skipped}"
                )
            else:
                allowed, title = info
                lines.append(
                    f"- {title} ({chat_id}): положительных реакций разрешено {len(allowed)}; "
                    f"постов {stats.posts}, реакций {stats.sent}, ошибок {stats.failed}, пропущено {stats.skipped}"
                )
        await message.answer("\n".join(lines))

    async def on_error(event: ErrorEvent) -> bool:
        log.error("%s: ошибка обработки обновления: %s", runtime.label, event.exception, exc_info=event.exception)
        return True

    if runtime.is_manager:
        async def on_forwarded_post(message: Message) -> None:
            target = forwarded_channel_post(message)
            if target is None:
                return
            chat_id, post_id = target
            if chat_id not in config.allowed_chat_ids:
                await message.answer("Этот канал не входит в ALLOWED_CHAT_IDS.")
                return
            controller = runtime.controller
            if controller.mass_running():
                await message.answer("Массовая реакция уже выполняется. Остановить: /stopreactall")
                return
            available, title, error = await collect_mass_executors(runtime, chat_id)
            if error is not None:
                await message.answer(error)
                return
            task = asyncio.create_task(run_mass_reactions(
                available, chat_id, post_id, post_id, None, title,
                report_bot=runtime.bot,
            ))
            controller.start_mass(task)
            bot_titles = ", ".join(executor.title for executor, _ in available)
            await message.answer(
                f"Пересланный пост {post_id} из {title} ({chat_id}). Запускаю реакции: "
                f"ботов: {len(available)} ({bot_titles}), задержка {MASS_REACTION_DELAY:g} с. "
                "Отчёт придёт по каждой реакции."
            )

        dp.message.register(on_forwarded_post, ForwardedChannelPost())

    dp.channel_post.register(on_channel_post)
    dp.my_chat_member.register(on_my_chat_member)
    dp.message.register(cmd_help, Command("start"))
    dp.message.register(cmd_help, Command("help"))
    dp.message.register(cmd_status, Command("status"))
    dp.message.register(cmd_stats, Command("stats"))
    dp.message.register(cmd_channels, Command("channels"))

    if runtime.is_manager:
        async def cmd_weights(message: Message) -> None:
            parts = (message.text or "").split(maxsplit=1)
            raw = parts[1].strip() if len(parts) > 1 else ""
            if not raw:
                await message.answer(weights_text(runtime.controller))
                return
            if raw.lower() == "reset":
                runtime.controller.weights = runtime.config.reaction_weights
                await message.answer("Приоритеты сброшены к значениям из .env.\n" + weights_text(runtime.controller))
                return
            try:
                new_weights = parse_reaction_weights(raw)
            except ConfigError as e:
                await message.answer(f"Ошибка: {e}")
                return
            runtime.controller.weights = new_weights
            await message.answer("Приоритеты обновлены.\n" + weights_text(runtime.controller))

        async def cmd_reactall(message: Message) -> None:
            controller = runtime.controller
            if controller.mass_running():
                await message.answer("Массовая реакция уже выполняется. Остановить: /stopreactall")
                return
            args = (message.text or "").split()[1:]
            if len(args) not in (3, 4):
                await message.answer(
                    "Использование: /reactall <chat_id> <from_message_id> <to_message_id> [эмодзи]\n"
                    "Пример: /reactall -1001234567890 100 250 ❤️"
                )
                return
            try:
                chat_id = int(args[0])
                from_id = int(args[1])
                to_id = int(args[2])
            except ValueError:
                await message.answer("chat_id, from_message_id и to_message_id должны быть целыми числами.")
                return
            if chat_id not in config.allowed_chat_ids:
                await message.answer("Этот канал не входит в ALLOWED_CHAT_IDS.")
                return
            if from_id < 1 or to_id < from_id:
                await message.answer("Нужно 1 <= from_message_id <= to_message_id.")
                return
            if to_id - from_id + 1 > MAX_MASS_REACTIONS:
                await message.answer(f"Слишком большой диапазон: максимум {MAX_MASS_REACTIONS} сообщений за раз.")
                return
            emoji_override = normalize_emoji(args[3]) if len(args) == 4 else None
            if emoji_override is not None and emoji_override not in POSITIVE_SET:
                await message.answer("Можно указать только стандартную положительную реакцию.")
                return
            available, title, error = await collect_mass_executors(runtime, chat_id, emoji_override)
            if error is not None:
                await message.answer(error)
                return
            task = asyncio.create_task(run_mass_reactions(
                available, chat_id, from_id, to_id, emoji_override, title,
                report_bot=runtime.bot,
            ))
            controller.start_mass(task)
            bot_titles = ", ".join(executor.title for executor, _ in available)
            await message.answer(
                f"Запускаю массовые реакции: {title} ({chat_id}), посты {from_id}-{to_id}, "
                f"ботов: {len(available)} ({bot_titles}), эмодзи: {emoji_override or 'случайно по приоритетам'}, "
                f"задержка {MASS_REACTION_DELAY:g} с. Отчёт придёт по каждой реакции."
            )

        async def cmd_stopreactall(message: Message) -> None:
            task = runtime.controller.mass_task
            if not runtime.controller.mass_running() or task is None:
                await message.answer("Активной массовой реакции нет.")
                return
            task.cancel()
            await message.answer("Остановка массовой реакции запрошена.")

        async def cmd_pause(message: Message) -> None:
            runtime.controller.paused = True
            await message.answer("Реакции приостановлены для всех ботов. Возобновить: /resume")

        async def cmd_resume(message: Message) -> None:
            runtime.controller.paused = False
            await message.answer("Реакции возобновлены для всех ботов.")

        dp.message.register(cmd_weights, Command("weights"))
        dp.message.register(cmd_reactall, Command("reactall"))
        dp.message.register(cmd_stopreactall, Command("stopreactall"))
        dp.message.register(cmd_pause, Command("pause"))
        dp.message.register(cmd_resume, Command("resume"))

    dp.errors.register(on_error)
    return dp


async def run_one_bot(runtime: BotRuntime) -> None:
    bot = runtime.bot
    dp = build_dispatcher(runtime)
    try:
        me = await bot.get_me()
        runtime.label = f"{runtime.title} @{me.username} (id {me.id})"
        runtime.state = "работает"
        await bot.delete_webhook(drop_pending_updates=True)
        log.info("%s: запущен", runtime.label)
        await dp.start_polling(
            bot,
            allowed_updates=ALLOWED_UPDATES,
            handle_signals=False,
            close_bot_session=False,
        )
    finally:
        runtime.state = "остановлен"
        pending = list(runtime.pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await bot.session.close()


async def supervise_bot(index: int, token: str, config: Config, total: int, controller: Controller) -> None:
    label = f"{bot_title(index)} (id {token.split(':', 1)[0]})"
    delay = 2.0
    while True:
        runtime = BotRuntime(Bot(token=token), label, config, index, total, controller=controller)
        controller.register(runtime)
        started = time.monotonic()
        try:
            await run_one_bot(runtime)
        except asyncio.CancelledError:
            raise
        except TelegramUnauthorizedError:
            runtime.state = "остановлен: токен отклонён"
            log.error("%s: Telegram отклонил токен, бот остановлен", runtime.label)
            return
        except Exception as e:
            runtime.state = "перезапуск"
            if time.monotonic() - started > 60:
                delay = 2.0
            log.warning("%s: сбой polling: %s; перезапуск через %.0f с", runtime.label, e, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
        else:
            runtime.state = "остановлен"
            log.info("%s: polling остановлен", runtime.label)
            return


async def run_all(config: Config) -> None:
    total = len(config.tokens)
    controller = Controller(config)
    await asyncio.gather(*(supervise_bot(i, token, config, total, controller) for i, token in enumerate(config.tokens, 1)))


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
        "Запуск ботов: %d; разрешённых чатов: %d; положительных реакций: %d; весов: %d; задержка %.0f-%.0f с",
        len(config.tokens), len(config.allowed_chat_ids), len(POSITIVE_REACTIONS),
        len(config.reaction_weights), MIN_DELAY, MAX_DELAY,
    )
    try:
        asyncio.run(run_all(config))
    except KeyboardInterrupt:
        log.info("Остановлено")


if __name__ == "__main__":
    main()
