# Food Calories Multimodal

Мультимодальная регрессия целевой переменной `total_calories` по изображению блюда (`rgb.png`), списку ингредиентов и нормализованной массе порции (`total_mass`).

## Результаты
- Базовый прогон (без `total_mass`, 8 эпох): `Test MAE = 72.08`.
- Итоговый прогон (с `total_mass`, очисткой `train` от `deprecated`, `AdamW` с `weight_decay`, `CosineAnnealingLR`, 12 эпох): лучший `Val MAE = 40.25`, **`Test MAE = 47.28`** (цель `< 50` выполнена).

## Структура проекта
- `scripts/dataset.py` — загрузка `dish.csv` и `ingredients.csv`, нормализация текста, датасет и `DataLoader`.
- `scripts/utils.py` — `MultimodalCaloriesModel` (`tf_efficientnet_b0` + `bert-base-uncased` + проекция `total_mass`), `seed_everything`, `train`, `evaluate_mae`.
- `notebook.ipynb` — EDA, обучение, инференс на `test`, разбор топ-5 ошибок с сохранёнными выводами.
- `sprint4_requirements.txt` — зависимости окружения.
- `data/` — локальные данные (`dish.csv`, `ingredients.csv`, `images/`), исключены через `.gitignore`.

## Запуск
1. Распаковать датасет в `data/` (`dish.csv`, `ingredients.csv`, `images/`).
2. Установить зависимости из `sprint4_requirements.txt`.
3. Выполнить все ячейки в `notebook.ipynb` на GPU (`cuda`).