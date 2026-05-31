# Eye Lab

Работа по анализу движений глаз на датасете **EMIP** (Eye Movement Information Prediction): подготовка данных, обучение моделей, эксперименты с гиперпараметрами и веб-инференс в реальном времени.

## Структура проекта

```
eye_lab/
├── README.md
├── docker-compose.yml          # запуск web в Docker
├── requirements.txt            # зависимости для ноутбука + web
├── eye_movement_lab_final_checked.ipynb
├── emip_model_sample_100000.csv
├── hyperparameter_experiments_results.csv
├── fixation_prediction_model_fixed.h5
├── movement_classifier_fixed.pkl
├── EMIP/
└── web/
    ├── Dockerfile
    ├── app.py
    └── static/
```

## Ноутбук

Основной артефакт — `eye_movement_lab_final_checked.ipynb`:

1. **Подготовка данных** — загрузка EMIP rawdata, очистка, нормализация координат, признаки движения, классы Fixation / Saccade / Regression.
2. **Модели** — LSTM (MSE фиксаций), Random Forest (Accuracy движений ~0.78).
3. **Сохранение моделей** — `.h5` и `.pkl` в корне проекта.
4. **Демо с веб-камерой** в ноутбуке (OpenCV).
5. **Эксперименты** — сетка LSTM-слоёв и размера окна → `hyperparameter_experiments_results.csv`.

Сплит по участникам (`Participant`), без утечки train/test.

| Задача | Базовая метрика (окно 10, 1 слой) |
|--------|-----------------------------------|
| Фиксации | MSE ~0.031 |
| Движения | Accuracy ~0.779 |

## Окружение (ноутбук)

```bash
cd eye_lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook eye_movement_lab_final_checked.ipynb
```

## Веб-инференс (`web/`)

Браузерный интерфейс: **камера на устройстве пользователя** (`getUserMedia`), кадры отправляются на сервер → оценка взгляда (OpenCV) → LSTM + Random Forest. Отрисовка точек и следа — в браузере (плавно, без дёрганья).

Так сервисом могут пользоваться **с любого компьютера/телефона** в сети: открыли URL → разрешили камеру → анализ идёт с **их** веб-камеры.

### Запуск локально

```bash
cd eye_lab
source .venv/bin/activate
pip install -r requirements.txt

cd web
python app.py
```

Откройте **http://127.0.0.1:8765** → «Включить камеру».

Доступ в локальной сети: `http://<IP-вашего-компьютера>:8765` (запуск с `HOST=0.0.0.0 python app.py`).

### Запуск в Docker

Модели **не копируются в образ** — монтируются с хоста (`docker-compose.yml` → `volumes`). Перед запуском положите в корень `eye_lab/`:

- `fixation_prediction_model_fixed.h5`
- `movement_classifier_fixed.pkl`
- `emip_model_sample_100000.csv`

```bash
cd eye_lab
docker compose up --build -d
```

Откройте **http://127.0.0.1:8765** (или IP сервера). Камера **в браузере** на устройстве пользователя.

Остановка: `docker compose down`.

Образ содержит только код `web/` и Python-зависимости — пересборка быстрее, большие `.h5`/`.pkl` остаются на диске.

Переменные: `HOST` (по умолчанию `0.0.0.0`), `PORT` (по умолчанию `8765`).

### Доступ из интернета

1. Разверните контейнер на VPS или пробросьте порт (ngrok, Cloudflare Tunnel).
2. Откройте сайт по **HTTPS** (или localhost) — браузер требует защищённый контекст для камеры.
3. Каждый пользователь работает со **своей** камерой; на сервере общий буфер LSTM на сессию (один активный поток кадров).

### API

| Метод | Путь | Описание |
|-------|------|----------|
| GET | `/` | Интерфейс |
| POST | `/api/process_frame` | JPEG-кадр с камеры → метрики + `meta` для отрисовки |
| GET | `/api/state` | Текущее состояние |
| POST | `/api/reset` | Сброс буфера LSTM |

## Модели

Обучите в ноутбуке (раздел 2) или положите в корень `eye_lab/`:

- `fixation_prediction_model_fixed.h5`
- `movement_classifier_fixed.pkl`

## Данные

- **EMIP/** — полный корпус rawdata.
- **emip_model_sample_*.csv** — подготовленный сэмпл из ноутбука.

## Ограничения

- Оценка взгляда (Haar + зрачок на кадре) — **приближённая**, не профессиональный eye-tracker.
- Тип движения (RF) чувствителен к **скорости сэмплов** (~120 ms в браузере vs 4 ms в EMIP); при слишком плавной траектории чаще будет Fixation.
- При нескольких одновременных пользователях нужна доработка (сессии / очередь) — сейчас один общий inference-движок на процесс.
