"""
event_logger.py — Модуль автоматического логирования событий.
Сохраняет JSON-лог и отправляет уведомления в Telegram.
"""

import json
import os
import requests
import time
from datetime import datetime, timedelta


class EventLogger:
    """
    Логирует события детекции в JSON-файл.
    Каждое событие: тип объекта, время, координаты, уверенность.
    """

    def __init__(self, log_path="D:/PythonProject/course_project/output/events_log.json"):
        self.log_path = log_path
        self.events = []           # Все события за всё время
        self.frame_events = []     # События текущего кадра
        self.frame_count = 0       # Счётчик обработанных кадров

        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        print(f"Логгер инициализирован: {log_path}")

    # ------------------------------------------------------------------
    # ДОБАВЛЕНИЕ СОБЫТИЙ
    # ------------------------------------------------------------------
    def add_car(self, bbox, confidence, frame_num, fps):
        """Логирует обнаружение машины."""
        self._add_event("CAR", bbox, confidence, frame_num, fps)

    def add_person(self, bbox, confidence, frame_num, fps):
        """Логирует обнаружение человека."""
        self._add_event("PERSON", bbox, confidence, frame_num, fps)

    def _add_event(self, event_type, bbox, confidence, frame_num, fps):
        """Внутренний метод добавления события."""
        (x1, y1), (x2, y2) = bbox
        w = x2 - x1
        h = y2 - y1
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        timestamp_seconds = frame_num / fps if fps > 0 else 0
        timestamp = str(timedelta(seconds=int(timestamp_seconds)))

        event = {
            "type": event_type,
            "timestamp": timestamp,
            "timestamp_seconds": round(timestamp_seconds, 2),
            "frame": frame_num,
            "bbox": {
                "x1": int(x1), "y1": int(y1),
                "x2": int(x2), "y2": int(y2),
                "width": int(w), "height": int(h)
            },
            "center": {"x": int(center_x), "y": int(center_y)},
            "confidence": round(float(confidence), 3) if confidence else None
        }

        self.events.append(event)
        self.frame_events.append(event)

    # ------------------------------------------------------------------
    # СВОДКА ПО КАДРУ
    # ------------------------------------------------------------------
    def get_frame_summary(self, frame_num):
        """
        Возвращает сводку по кадру и очищает буфер.
        Вызывать ОДИН раз после обработки каждого кадра.
        """
        cars = [e for e in self.frame_events if e["type"] == "CAR"]
        people = [e for e in self.frame_events if e["type"] == "PERSON"]

        summary = {
            "frame": frame_num,
            "total_objects": len(self.frame_events),
            "cars": len(cars),
            "people": len(people),
            "events": self.frame_events.copy()
        }

        self.frame_events = []  # Очищаем для следующего кадра
        self.frame_count += 1

        return summary

    # ------------------------------------------------------------------
    # СОХРАНЕНИЕ ЛОГА
    # ------------------------------------------------------------------
    def save(self):
        """Сохраняет все события в JSON-файл."""
        log_data = {
            "metadata": {
                "created": datetime.now().isoformat(),
                "total_events": len(self.events),
                "total_frames_processed": self.frame_count
            },
            "events": self.events
        }

        with open(self.log_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        print(f"Лог сохранён: {self.log_path}")
        print(f"   Всего событий: {len(self.events)}")
        return self.log_path

    # ------------------------------------------------------------------
    # СТАТИСТИКА
    # ------------------------------------------------------------------
    def get_statistics(self):
        """Возвращает статистику по всем событиям."""
        cars = [e for e in self.events if e["type"] == "CAR"]
        people = [e for e in self.events if e["type"] == "PERSON"]

        unique_frames = len(set(e["frame"] for e in self.events))

        return {
            "total_events": len(self.events),
            "total_cars": len(cars),
            "total_people": len(people),
            "unique_frames": unique_frames,
            "avg_cars_per_frame": round(len(cars) / max(1, self.frame_count), 2),
            "avg_people_per_frame": round(len(people) / max(1, self.frame_count), 2),
        }

    def print_statistics(self):
        """Выводит статистику в консоль."""
        stats = self.get_statistics()
        print("\n" + "=" * 50)
        print("СТАТИСТИКА ДЕТЕКЦИИ")
        print("=" * 50)
        print(f"Всего событий:        {stats['total_events']}")
        print(f"🚗 Обнаружено машин:     {stats['total_cars']}")
        print(f"🚶 Обнаружено людей:     {stats['total_people']}")
        print(f"Кадров с объектами:   {stats['unique_frames']}")
        print(f"Среднее машин/кадр:   {stats['avg_cars_per_frame']}")
        print(f"Среднее людей/кадр:   {stats['avg_people_per_frame']}")
        print("=" * 50)


# ======================================================================
# TELEGRAM-УВЕДОМЛЕНИЯ
# ======================================================================
class TelegramNotifier:
    """
    Отправляет уведомления о детекциях в Telegram.
    Можно использовать отдельно или вместе с EventLogger.
    """

    def __init__(self, bot_token=None, chat_id=None):
        self.bot_token = bot_token or "8621196244:AAFgWJqnCpS1YX98brORIGwIKYJXt4mY670"
        self.chat_id = chat_id or "1086033065"
        self.enabled = bool(self.bot_token and self.chat_id)

        if self.enabled:
            print(f"Telegram-уведомления ВКЛЮЧЕНЫ (чат ID: {self.chat_id})")
            self._send_message("Система видеонаблюдения запущена")
        else:
            print("Telegram-уведомления ОТКЛЮЧЕНЫ (нет токена/chat_id)")

    # ------------------------------------------------------------------
    # ОТПРАВКА СООБЩЕНИЙ
    # ------------------------------------------------------------------
    def _send_message(self, text):
        """Отправляет текстовое сообщение в Telegram."""
        if not self.enabled:
            return

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        data = {
            "chat_id": self.chat_id,
            "text": text[:4000],  # Telegram ограничивает длину
            "parse_mode": "HTML"
        }
        try:
            response = requests.post(url, data=data, timeout=5)
            if response.status_code != 200:
                print(f"Ошибка Telegram: {response.text[:100]}")
        except Exception as e:
            print(f"Ошибка отправки в Telegram: {e}")

    def _send_photo(self, photo_path, caption=None):
        """Отправляет фото с подписью в Telegram."""
        if not self.enabled or not os.path.exists(photo_path):
            return

        url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"

        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {
                "chat_id": self.chat_id,
                "caption": (caption or "")[:1000],
                "parse_mode": "HTML"
            }
            try:
                response = requests.post(url, files=files, data=data, timeout=10)
                if response.status_code != 200:
                    print(f"Ошибка отправки фото: {response.text[:100]}")
            except Exception as e:
                print(f"Ошибка отправки фото в Telegram: {e}")

    # ------------------------------------------------------------------
    # УВЕДОМЛЕНИЯ
    # ------------------------------------------------------------------
    def notify_summary(self, frame_num, fps, cars_count, people_count, frame_path=None):
        """
        Отправляет сводку по кадру (с фото или без).
        Вызывать если cars_count > 0 или people_count > 0.
        """
        if cars_count == 0 and people_count == 0:
            return

        timestamp = frame_num / fps if fps > 0 else 0
        minutes = int(timestamp // 60)
        seconds = int(timestamp % 60)
        time_str = f"{minutes:02d}:{seconds:02d}"

        parts = []
        if cars_count > 0:
            parts.append(f"🚗 Машин: {cars_count}")
        if people_count > 0:
            parts.append(f"🚶 Людей: {people_count}")

        text = (
            f"<b>Обнаружены объекты</b> — кадр {frame_num} ({time_str})\n"
            + "\n".join(parts)
        )

        if frame_path and (cars_count + people_count >= 3):
            # Отправляем фото только если много объектов
            self._send_photo(frame_path, caption=text)
        else:
            self._send_message(text)

    def notify_statistics(self, stats):
        """Отправляет итоговую статистику."""
        text = (
            f"<b>ИТОГОВАЯ СТАТИСТИКА</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f" Всего событий: {stats['total_events']}\n"
            f"🚗 Машин: {stats['total_cars']}\n"
            f"🚶 Людей: {stats['total_people']}\n"
            f"Кадров с объектами: {stats['unique_frames']}\n"
            f"Среднее машин/кадр: {stats['avg_cars_per_frame']}\n"
            f"Среднее людей/кадр: {stats['avg_people_per_frame']}"
        )
        self._send_message(text)

    def notify_startup(self, video_path, total_frames):
        """Уведомление о начале обработки."""
        text = (
            f"<b>Начало обработки видео</b>\n"
            f"Файл: {os.path.basename(video_path)}\n"
            f"Кадров: {total_frames}"
        )
        self._send_message(text)

    def notify_shutdown(self):
        """Уведомление о завершении."""
        self._send_message("<b>Обработка видео завершена</b>")


# ======================================================================
# ТЕСТ (если запустить файл отдельно)
# ======================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("ТЕСТ МОДУЛЯ ЛОГИРОВАНИЯ")
    print("=" * 50)

    # Тест логгера
    logger = EventLogger("test_log.json")
    logger.add_car(((100, 200), (300, 350)), 1.23, 150, 30.0)
    logger.add_person(((400, 100), (480, 400)), None, 150, 30.0)

    summary = logger.get_frame_summary(150)
    print(f"Сводка: {json.dumps(summary, indent=2, ensure_ascii=False)}")

    logger.save()
    logger.print_statistics()

    # Тест Telegram
    notifier = TelegramNotifier()
    notifier.notify_startup("test_video.mp4", 1000)
    notifier.notify_summary(150, 30.0, 1, 1)
    notifier.notify_statistics(logger.get_statistics())
    notifier.notify_shutdown()

    print("\nТест завершён! Проверь Telegram и test_log.json")