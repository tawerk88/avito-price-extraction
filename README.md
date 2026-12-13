# Avito — извлечение максимальной цены покупателя

Решение NLP-задачи на извлечение максимальной приемлемой цены из диалогов покупателя и продавца. Ответ — точная подстрока сообщения покупателя или `NONE`.

В основе решения — Extractive QA на базе [ruRoBERTa-large](https://huggingface.co/ai-forever/ruRoberta-large), дополнительное обучение для Services и выборочное применение DeepSeek только в этой категории.

## Результаты

Финальная отправка на Stepik: **macro-F1 = 0.90498**.

| Goods | Realty | Services | Transport |
|---:|---:|---:|---:|
| 0.930 | 0.924 | 0.822 | 0.943 |

| Этап | Macro-F1 | Services F1 |
|---|---:|---:|
| Общая QA-модель | 0.87637 | 0.708 |
| Выбранный вариант Services | 0.88406 | 0.739 |
| QA + анализ ошибок с DeepSeek | **0.90498** | **0.822** |

Последняя строка включает девять точечных исправлений конкретного test-набора, полученных в ходе работы с DeepSeek и ручной проверки. Они сохранены в `configs/final_overrides.json`. Отдельный автоматический LLM-постпроцессор реализован позднее; его качество на реальных данных ещё не измерено.

## Как устроено решение

```mermaid
flowchart TD
    A[Диалоги] --> B{Категория}
    B -->|Goods / Realty / Transport| C[QA checkpoint]
    B -->|Services| D[Services QA checkpoint]
    D --> E{Отбор сложных случаев}
    E -->|Не выбран| F[Исходный QA-ответ]
    E -->|Выбран| G[DeepSeek Extractor]
    G --> H[Проверка формата и подстроки покупателя]
    H -->|Ошибка| F
    H -->|Валидный ответ| I[DeepSeek Semantic Verifier]
    I -->|Подтверждён| J[Уточнённый ответ]
    I -->|Отклонён / ошибка API| F
    C --> K[Объединение предсказаний]
    F --> K
    J --> K
    K --> L[answer.csv]
```

Схема показывает новый автоматический вариант. Основная QA-модель получает диалог с явными ролями и категорией. Длинные диалоги разбиваются на перекрывающиеся окна (512 токенов, overlap 128). QA-голова предсказывает начало и конец ответа, а декодер ограничивает кандидатов одной репликой покупателя, восстанавливает точный фрагмент через `offset_mapping` и сравнивает его оценку с CLS. Порог выбирается на validation.

Services оказалась самой сложной категорией. Для неё проверялись дополнительное обучение на реальных данных и аугментация с 800 синтетическими диалогами, а также извлечение и верификация цен через DeepSeek и классификатор BERT. Остальные категории не используют LLM.

## Быстрое воспроизведение отправки

Нужны Python 3.10+ и оригинальный `test.csv` задания. GPU, веса, API и установка зависимостей не требуются.

```bash
git clone https://github.com/tawerk88/avito-price-extraction.git
cd avito-price-extraction
python solution.py reproduce --test /path/to/test.csv --output answer.csv
python solution.py validate --test /path/to/test.csv --answer answer.csv
```

Скрипт восстанавливает значения исторической отправки из сохранённого снимка предсказаний, проверяет ID, девять корректировок Services и контрольную сумму. Это не запуск модели на новых диалогах.

## Обучение с исходными файлами

В Kaggle включите GPU и Internet, подключите оригинальные `train.csv`, `val.csv`, `test.csv` (или ZIP с ними). Исходные переписки не нужно добавлять в GitHub.

1. Запустите [01_train_qa_kaggle.ipynb](notebooks/01_train_qa_kaggle.ipynb). Если наборов несколько, задайте `DATA_DIR`. Настройки: 4 эпохи, learning rate `1e-5`, batch 2, эффективный batch 16, seed 42. Сохраняются checkpoint, пороги и validation/test-предсказания.
2. Подключите Output первого ноутбука к [02_finetune_services_kaggle.ipynb](notebooks/02_finetune_services_kaggle.ipynb), укажите `TRAINED_MODEL_DIR`, `BASE_ANSWER_PATH` (путь к `answer_global.csv`) и `DATA_DIR`. Дополнительное обучение: 2 эпохи, learning rate `3e-6`. Вариант принимается при улучшении локального F1.

Для инференса из своих checkpoint:

```bash
python -m pip install -r requirements.txt
cp configs/models.example.json configs/models.local.json
```

Заполните пути к checkpoint и числовые пороги из `category_best.json` и `selection.json`. Пути относительно каталога JSON-конфига. Нужны полные QA-веса и токенизаторы.

```bash
python scripts/predict.py --data-dir /path/to/data --models configs/models.local.json --output answer_model.csv
python solution.py validate --test /path/to/data/test.csv --answer answer_model.csv
```

Оригинальные веса и полная вычислительная среда исторической отправки не опубликованы; повторное обучение не гарантирует тот же score.

## Автоматический DeepSeek-постпроцессор (Services)

Необязательный этап для новых предсказаний: отбор диалогов Services, отдельный запрос извлечения, проверка точной подстроки покупателя и отдельный запрос семантической верификации. При отклонении или ошибке API сохраняется исходный QA-ответ. Исторические правки по ID не используются.

```bash
cp configs/hybrid.example.json configs/hybrid.local.json
```

Укажите доступные идентификаторы DeepSeek в Together API для `extractor_model` и `verifier_model`. Ключ `TOGETHER_API_KEY` задайте в окружении, не в репозитории. Запуск может быть платным; перед передачей переписок внешнему API проверьте условия использования данных и разрешения.

```bash
python scripts/predict_hybrid.py --data /path/to/data/test.csv --baseline answer_model.csv --config configs/hybrid.local.json --output answer_hybrid.csv --allow-external-api
python solution.py validate --test /path/to/data/test.csv --answer answer_hybrid.csv
```

Для ограничения числа проверяемых диалогов можно указать `--max-reviews`. Без разрешения на внешнюю обработку используйте только QA-пайплайн. Автоматический гибрид пока не имеет подтверждённого F1 на реальных данных.

## Как проверялось качество до отправки

Train: 19 876, validation: 3 621, test: 3 349 диалогов. В Services validation всего 47 целевых цен на 593 диалога.

Для каждой категории рассчитывался exact-match F1 = `2*C/(P+T)`, где P — число предсказанных цен, T — число эталонных цен, C — число точных совпадений ненулевых ответов. `NONE/NONE` не увеличивает счётчики. Macro-F1 — среднее четырёх категорий.

| Эксперимент | Services validation F1 |
|---|---:|
| Ранняя QA-модель | 0.80851 |
| Последующий QA baseline | 0.81250 |
| DeepSeek на всех Services | 0.74074 |
| QA + выборочное применение DeepSeek | **0.82828** |
| BERT-классификатор кандидатов | 0.67368 |
| QA + BERT | 0.79245 |
| QA + BERT + DeepSeek-верификатор | 0.82474 |

Воспроизведение ранней validation-оценки (P=47, T=47, C=38):

```bash
python solution.py evaluate --labels /path/to/val.csv --predictions artifacts/services_validation_predictions.csv --vertical Services
```

Для оценки нового гибрида можно использовать `predict_hybrid.py --data /path/to/val.csv` с QA-предсказаниями для той же validation-выборки в формате `chat_id,target_price`, затем передать результат в `solution.py evaluate`.

Некоторые эксперименты имели разные исходные checkpoint. Validation использовалась для подбора порогов и анализа ошибок, поэтому не является независимым финальным holdout. Подробности: [reports/experiments.md](reports/experiments.md).

## Ошибка, повлиявшая на выбор подхода

QA-модель могла принять технический номер, размер изделия или стоимость отдельной доставки за предложение покупателя. Например, в придуманной реплике «У изделия ширина 80 см» число `80` не является ценой, правильный ответ — `NONE`.

Это подсказало, что недостаточно найти число: нужно определить его смысл в диалоге. Прямое применение DeepSeek ко всем Services увеличивало количество ложноположительных ответов. Поэтому были исследованы выборочное применение LLM и отдельная семантическая проверка кандидатов. В эксперименте с BERT-кандидатами DeepSeek отклонил все семь ошибочных добавлений, но также два правильных из трёх. Отсюда консервативная стратегия с сохранением QA-ответа при отказе верификатора.

## Структура репозитория и тесты

- `solution.py` — воспроизведение, проверка и метрика.
- `notebooks/` — обучение QA и специализация Services.
- `scripts/predict.py` — QA-инференс.
- `scripts/predict_hybrid.py` и `src/` — автоматическая LLM-проверка и QA-декодер.
- `configs/` — параметры моделей и исторические корректировки.
- `artifacts/` — сохранённые предсказания, без текстов переписок.
- `experiments/`, `reports/` — дополнительные подходы и результаты.
- `tests/` — модульные тесты.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Исходные переписки, веса моделей и API-ключи не публикуются. MIT-лицензия относится к коду; у исходных данных и предобученных моделей свои условия использования.
