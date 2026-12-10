import asyncio
import logging
import os
from typing import Dict, List

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, CallbackQuery
from aiogram.utils.keyboard import InlineKeyboardBuilder
from dotenv import load_dotenv
from groq import AsyncGroq, APIConnectionError, AuthenticationError, RateLimitError

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

if not TELEGRAM_BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError(
        "Не найдены TELEGRAM_BOT_TOKEN или GROQ_API_KEY. "
        "Заполни файл .env по примеру .env.example."
    )

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()
groq = AsyncGroq(api_key=GROQ_API_KEY)

# История хранится отдельно для каждого пользователя и действует
# до перезапуска программы или очистки диалога.
user_histories: Dict[int, List[dict]] = {}
MAX_HISTORY_MESSAGES = 12  # последние 6 пар вопрос/ответ
MAX_TELEGRAM_LENGTH = 4000
SYSTEM_PROMPT = """Ты — полезный ИИ-помощник для обычного общения и учёбы.

Стиль ответов:
- Отвечай на языке пользователя, по умолчанию — на русском.
- Пиши естественно, простыми словами, как в обычном разговоре.
- Обычно отвечай кратко: 2–5 предложений, без длинных вступлений.
- Сразу отвечай на вопрос, не повторяй его другими словами.
- Не используй таблицы и заголовки, если пользователь этого не просит.
- Списки используй только тогда, когда они действительно упрощают ответ.
- Сложные термины объясняй простым языком.
- Для школьных вопросов давай понятные ответы без излишне научного стиля.

Точность:
- Не придумывай факты, цифры и источники.
- Если не уверен, честно обозначь это.
- Если вопрос требует подробного ответа, отвечай подробнее.
- Если запрос непонятен, задай один короткий уточняющий вопрос.
"""


def main_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="🧹 Очистить диалог", callback_data="clear_history")
    builder.button(text="ℹ️ Помощь", callback_data="show_help")
    builder.adjust(1)
    return builder.as_markup()


async def send_long_message(message: Message, text: str) -> None:
    """Отправляет длинный ответ частями, не превышая лимит Telegram."""
    text = text or "Не удалось получить ответ. Попробуй задать вопрос ещё раз."
    for start in range(0, len(text), MAX_TELEGRAM_LENGTH):
        await message.answer(text[start : start + MAX_TELEGRAM_LENGTH])


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    user_histories.pop(message.from_user.id, None)
    await message.answer(
        "Привет! Я ИИ-помощник на базе Groq.\n\n"
        "Напиши вопрос обычным сообщением — я постараюсь помочь.\n\n"
        "Команды:\n"
        "/help — что умеет бот\n"
        "/clear — очистить историю диалога",
        reply_markup=main_keyboard(),
    )


@dp.message(Command("help"))
async def help_handler(message: Message) -> None:
    await message.answer(
        "Я могу отвечать на вопросы, объяснять темы, помогать с идеями, "
        "пересказывать тексты и помогать с учёбой.\n\n"
        "Я помню последние сообщения в текущем диалоге, пока программа запущена. "
        "Ответы ИИ могут содержать ошибки — проверяй важную информацию.\n\n"
        "Чтобы начать разговор заново, используй /clear.",
        reply_markup=main_keyboard(),
    )


@dp.message(Command("clear"))
async def clear_handler(message: Message) -> None:
    user_histories.pop(message.from_user.id, None)
    await message.answer("История диалога очищена. Можем начать сначала.", reply_markup=main_keyboard())


@dp.callback_query(F.data == "clear_history")
async def clear_callback(callback: CallbackQuery) -> None:
    user_histories.pop(callback.from_user.id, None)
    await callback.answer("История очищена")
    if callback.message:
        await callback.message.answer("Диалог очищен. Задай новый вопрос.", reply_markup=main_keyboard())


@dp.callback_query(F.data == "show_help")
async def help_callback(callback: CallbackQuery) -> None:
    await callback.answer()
    if callback.message:
        await callback.message.answer(
            "Отправь мне вопрос сообщением. Для очистки переписки нажми «Очистить диалог» "
            "или отправь команду /clear."
        )


@dp.message(F.text)
async def chat_handler(message: Message) -> None:
    user_id = message.from_user.id
    user_text = (message.text or "").strip()
    if not user_text:
        await message.answer("Напиши текстовый вопрос.")
        return

    history = user_histories.setdefault(user_id, [])
    request_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_text},
    ]

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    try:
        completion = await groq.chat.completions.create(
            model=GROQ_MODEL,
            messages=request_messages,
            temperature=0.6,
            max_completion_tokens=700,
        )
        answer = completion.choices[0].message.content or "Не удалось сформировать ответ."

        # Сохраняем вопрос и ответ, но ограничиваем размер истории.
        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])
        user_histories[user_id] = history[-MAX_HISTORY_MESSAGES:]

        await send_long_message(message, answer)

    except RateLimitError:
        await message.answer(
            "Сейчас достигнут лимит запросов Groq. Подожди немного и попробуй снова."
        )
    except AuthenticationError:
        logging.exception("Ошибка авторизации Groq")
        await message.answer("Не удалось подключиться к ИИ: проверь API-ключ Groq в настройках.")
    except APIConnectionError:
        logging.exception("Ошибка соединения с Groq")
        await message.answer("Не удалось связаться с сервисом ИИ. Проверь интернет и попробуй позже.")
    except Exception:
        logging.exception("Неожиданная ошибка при обработке сообщения")
        await message.answer("Произошла ошибка. Попробуй ещё раз позже.")


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        await dp.start_polling(bot)
    finally:
        await groq.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
