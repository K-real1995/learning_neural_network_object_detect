# Обучение детектора объектов — от фото до рамок на картинке

**Научитесь собирать свой детектор:** модель сама находит объекты на фото, рисует вокруг них рамки и подписывает класс («кружка», «куб», «шар»). Здесь проходится **полный цикл обучения** — от снимков и разметки до готовой модели и проверки на новых изображениях.

Это не «чёрный ящик из интернета»: вы видите каждый шаг — данные, конфиги, обучение, результат.

---

## Как это выглядит

**Часть 1** — модель находит один объект и обводит его рамкой с подписью класса:

![Детекция кружки: одна рамка и подпись mug](single_object/outputs/pred_mug_0042.png)

**Часть 2** — в одном кадре несколько объектов, у каждого своя рамка и класс (`cube` / `ball`):

![Несколько объектов в кадре: куб и шар с подписями классов](multi_object/outputs/example_scene_0062.png)

Полные галереи результатов: [single_object/outputs/](single_object/outputs/) и [multi_object/outputs/](multi_object/outputs/).

---

## Зачем это нужно

Классификация отвечает на вопрос «что на фото?». Детекция отвечает на три сразу:

- **сколько** объектов в кадре;
- **где** каждый из них (координаты рамки);
- **что** это за объект (класс).

Так работают счётчики товаров на полке, контроль брака на конвейере, разметка кадров для роботов и многие системы видеонаблюдения. Этот репозиторий показывает **промышленный пайплайн** на [TensorFlow Object Detection API](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2.md) — тот же подход, что используют при дообучении готовых моделей под свои задачи.

---

## Что внутри: две ступени сложности

| Часть | Папка | Задача | Объекты |
|-------|-------|--------|---------|
| **1** | [single_object](single_object/) | Один класс, один объект в кадре | `mug` — кружка |
| **2** | [multi_object](multi_object/) | Два класса, несколько объектов в кадре | `cube` — куб, `ball` — шар |

Сначала осваиваете простой случай (одна рамка на фото), затем усложняете: несколько рамок, два класса, типичные ошибки (пропуск объекта, путаница классов).

```mermaid
flowchart LR
  Photos[Фото] --> Annot[Разметка annot.csv]
  Annot --> TFRec[TFRecord]
  TFRec --> Train[Обучение SSD MobileNet]
  Train --> Model[Чекпоинт модели]
  Model --> Infer[Инференс на новых фото]
  Infer --> Out[outputs с рамками]
```

---

## Быстрый старт

**Нужно:** Python 3.10, ~3–5 ГБ на зависимости и модели, Windows или Linux.

### Шаг 1. Окружение (один раз)

```powershell
cd путь\к\10_10_learning_neural_network_object_detect
.\scripts\setup_env.ps1
```

Скрипт создаёт `.venv`, ставит TensorFlow, клонирует [`tensorflow/models`](../tensorflow_models) рядом с репозиторием и настраивает Object Detection API.

Перед обучением в каждой новой сессии PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:TF_MODELS_DIR = "..\tensorflow_models"
$Stub = "$PWD\scripts\official_stub"
$env:PYTHONPATH = "$Stub;$env:TF_MODELS_DIR\research;$env:TF_MODELS_DIR\research\slim"
```

Проверка:

```powershell
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

### Один или несколько объектов

Подробные инструкции и описание датасета:

- [single_object/README.md](single_object/README.md) — один класс
- [multi_object/README.md](multi_object/README.md) — два класса

### Шаг 3. Всё подряд (опционально)

```powershell
.\scripts\run_all.ps1 -Part1Steps 2000 -Part2Steps 3000
```

---

## GPU или CPU

По умолчанию в `requirements.txt` может установиться **CPU-сборка** TensorFlow — обучение работает, но медленнее.

Для **NVIDIA GPU** переустановите TensorFlow с поддержкой CUDA:

```powershell
pip uninstall tensorflow tensorflow-intel -y
pip install "tensorflow==2.15.1"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## Полезные скрипты

| Скрипт | Что делает |
|--------|------------|
| `scripts/setup_env.ps1` | Первичная настройка окружения и OD API |
| `scripts/prepare_part.ps1 -Part 1\|2` | Датасет, TFRecord, `pipeline.config`, pretrained-модель |
| `scripts/train.py` | Запуск обучения |
| `scripts/run_inference.py` | Детекция на тестовых фото → папка `outputs/` |
| `scripts/run_all.ps1` | Полный прогон обеих частей |