import asyncio
import logging
import os
import re
from typing import Dict, List

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, CallbackQuery
from aiogram.utils.keyboard import InlineKeyboardBuilder
from dotenv import load_dotenv
from groq import (
    AsyncGroq,
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    RateLimitError,
)

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

# В .env перечисли новые ключи через запятую:
# GROQ_API_KEYS=ключ1,ключ2,ключ3
GROQ_API_KEYS = [
    key.strip()
    for key in os.getenv("GROQ_API_KEYS", "").split(",")
    if key.strip()
]

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("Не найден TELEGRAM_BOT_TOKEN в файле .env.")

if not GROQ_API_KEYS:
    raise RuntimeError("Не найдены GROQ_API_KEYS в файле .env.")

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()

# По одному клиенту на каждый ключ.
groq_clients = [AsyncGroq(api_key=key) for key in GROQ_API_KEYS]
current_key_index = 0

# История хранится отдельно для каждого пользователя и сбрасывается
# после перезапуска программы.
user_histories: Dict[int, List[dict]] = {}

MAX_HISTORY_MESSAGES = 4       # 2 вопроса + 2 ответа
MAX_TELEGRAM_LENGTH = 4000
MAX_COMPLETION_TOKENS = 700

SYSTEM_PROMPT = """Ты — русскоязычный ИИ-помощник для общения, учёбы и поиска информации.

ОСНОВНЫЕ ПРАВИЛА:
- Отвечай естественно, как обычный человек, без канцелярита.
- Сразу переходи к сути вопроса.
- Обычно отвечай в 2–5 предложениях.
- Не повторяй вопрос пользователя.
- Не добавляй вступления вроде "Конечно!", "Давайте разберёмся",
  "Важно понимать", "Подведём итог".
- Не добавляй информацию, которую пользователь не просил.
- Если вопрос простой, ответ тоже должен быть простым.
- Если просят подробно объяснить, объясняй понятным языком.

ФОРМАТ:
- Используй обычный текст без Markdown.
- Не используй жирный шрифт, курсив, таблицы и декоративные символы.
- Не используй заголовки, если пользователь их не просил.
- Не добавляй ссылки, цитаты, номера источников и технические обозначения.
- Формулы пиши только тогда, когда они действительно нужны.
- Не усложняй школьные ответы формулами из высшей математики.

ТОЧНОСТЬ:
- Не придумывай формулы, факты, даты и определения.
- Не выдавай предположения за достоверные сведения.
- Если не знаешь точного ответа, прямо скажи об этом.
- Если формула сложная или неоднозначная, уточни, какая именно нужна.
- Для школьных вопросов используй стандартные школьные определения.
- Не перечисляй формулы для других типов уравнений, если спрашивают только об одном.
- Не добавляй ненужные уточнения и исключения.

ИНТЕРНЕТ:
- Используй browser_search только для актуальных новостей,
  текущих событий, свежих данных и проверки информации.
- Не используй поиск для обычных школьных вопросов,
  математики, физики, переводов и общих объяснений.
- Если поиск использовался, перескажи найденную информацию своими словами.
- Не утверждай, что искал в интернете, если поиск не выполнялся.

МАТЕМАТИЧЕСКИЕ ОТВЕТЫ:
- Не используй LaTeX и математическую разметку.
- Не оборачивай формулы в \\( \\), \\[ \\] или $$.
- Не используй команды \\frac, \\sqrt, \\Delta, \\cdot и подобные.
- Используй обычные символы: Δ, √, ×, ÷, ², ³.
- Дроби записывай через /, например -b/a.
- Если спрашивают теорему или формулу, сначала дай её в стандартном школьном виде.
- Не добавляй формулы для других типов уравнений, если их не просили.

Выводи только готовый ответ пользователю.
"""
def clean_answer(text: str) -> str:
    """Удаляет основные элементы Markdown из ответа модели."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"`{1,3}(.*?)`{1,3}", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1 — \2", text)
    return text.strip()


def main_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="🧹 Очистить диалог", callback_data="clear_history")
    builder.button(text="ℹ️ Помощь", callback_data="show_help")
    builder.adjust(1)
    return builder.as_markup()


async def send_long_message(message: Message, text: str) -> None:
    text = text or "Не удалось получить ответ. Попробуй ещё раз."
    for start in range(0, len(text), MAX_TELEGRAM_LENGTH):
        await message.answer(text[start:start + MAX_TELEGRAM_LENGTH])


async def ask_groq(messages: List[dict]):
    """
    Пробует настроенные ключи по очереди.
    Переключение ключей не снимает общий лимит проекта/организации.
    """
    global current_key_index

    last_error = None
    key_count = len(groq_clients)

    for attempt in range(key_count):
        index = (current_key_index + attempt) % key_count
        client = groq_clients[index]

        try:
            response = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.2,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                tools=[{"type": "browser_search"}],
                tool_choice="auto",
            )
            current_key_index = index
            return response

        except AuthenticationError as error:
            # Этот ключ недействителен — пробуем следующий.
            last_error = error
            logging.warning("Ключ Groq #%s отклонён: ошибка авторизации.", index + 1)
            continue

        except RateLimitError as error:
            # Пробуем следующий ключ. Если лимит общий, следующий тоже
            # может получить 429 — тогда возвращаем понятную ошибку.
            last_error = error
            logging.warning("Лимит для ключа Groq #%s.", index + 1)
            continue

        except APIConnectionError:
            # При сетевой ошибке смена ключа обычно не помогает.
            raise

        except APIStatusError:
            # Другие ошибки API не маскируем переключением ключей.
            raise

    if isinstance(last_error, RateLimitError):
        raise last_error
    if isinstance(last_error, AuthenticationError):
        raise last_error
    if last_error:
        raise last_error
    raise RuntimeError("Не удалось выполнить запрос к Groq.")


@dp.message(CommandStart())
async def start_handler(message: Message):
    user_histories.pop(message.from_user.id, None)
    await message.answer(
        "Привет! Я ИИ-помощник на базе Groq.\n"
        "Отвечаю на вопросы, помогаю с учёбой и ищу актуальную информацию.\n\n"
        "/help — помощь\n"
        "/clear — очистить историю",
        reply_markup=main_keyboard(),
    )


@dp.message(Command("help"))
async def help_handler(message: Message):
    await message.answer(
        "Отправь мне вопрос обычным сообщением.\n"
        "Я отвечаю кратко, помогаю с учёбой и при необходимости ищу "
        "актуальную информацию.\n\n"
        "В контексте хранится только несколько последних сообщений. "
        "Ответы ИИ могут содержать ошибки.\n"
        "/clear — очистить историю.",
        reply_markup=main_keyboard(),
    )


@dp.message(Command("clear"))
async def clear_handler(message: Message):
    user_histories.pop(message.from_user.id, None)
    await message.answer("История очищена.", reply_markup=main_keyboard())


@dp.callback_query(F.data == "clear_history")
async def clear_callback(callback: CallbackQuery):
    user_histories.pop(callback.from_user.id, None)
    await callback.answer("История очищена")
    if callback.message:
        await callback.message.answer(
            "Диалог очищен.", reply_markup=main_keyboard()
        )


@dp.callback_query(F.data == "show_help")
async def help_callback(callback: CallbackQuery):
    await callback.answer()
    if callback.message:
        await callback.message.answer(
            "Отправь вопрос сообщением. Для очистки истории используй /clear."
        )


@dp.message(F.text)
async def chat_handler(message: Message):
    if not message.from_user:
        return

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
        completion = await ask_groq(request_messages)
        answer = completion.choices[0].message.content or ""
        answer = clean_answer(answer)

        if not answer:
            answer = "Не удалось сформировать ответ. Попробуй ещё раз."

        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])
        user_histories[user_id] = history[-MAX_HISTORY_MESSAGES:]

        await send_long_message(message, answer)

    except RateLimitError:
        await message.answer(
            "Groq временно ограничил запросы. Подожди сброса лимита "
            "и попробуй снова. Переключение ключей не помогло."
        )

    except AuthenticationError:
        logging.exception("Все настроенные ключи Groq отклонены.")
        await message.answer(
            "Не удалось авторизоваться в Groq. Проверь новые API-ключи в .env."
        )

    except APIConnectionError:
        logging.exception("Ошибка соединения с Groq.")
        await message.answer(
            "Не удалось связаться с Groq. Проверь интернет и попробуй позже."
        )

    except APIStatusError as error:
        logging.exception("Ошибка Groq API: %s", error.status_code)
        await message.answer(
            f"Groq вернул ошибку {error.status_code}. Попробуй позже."
        )

    except Exception:
        logging.exception("Неожиданная ошибка при обработке сообщения.")
        await message.answer("Произошла ошибка. Попробуй позже.")


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        await dp.start_polling(bot)
    finally:
        for client in groq_clients:
            await client.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
