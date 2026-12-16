# Rust LLM — детекция коррозии на металле

Бинарная сегментация ржавчины на фотографиях: U-Net находит
корродированные пиксели, скрипт сохраняет маску, наложение и долю
коррозии. Обучение — на Ostrava (плотные маски) и Virginia Tech
(полигоны, неполная разметка).

## Быстрый старт

### 1. Окружение

Нужен Python 3.10–3.13 и отдельное виртуальное окружение: в системном
Python 3.13 пакета `torch` нет.

```powershell
cd C:\Users\root\Desktop\Susu_project\Rust_LLM
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Для CUDA поставьте сборку torch под свой драйвер. Проверенная
связка — `torch 2.14.1+cu130` на драйвере 621.01:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Актуальный список сборок: https://pytorch.org/get-started/locally/

На GTX 1660 SUPER (Turing) fp16-путь cuDNN в этой сборке даёт NaN.
Поэтому инференс по умолчанию считает в fp32, а обучение с `--amp`
само проверяет модель и отключает AMP, если видит NaN.

Проверка:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. Инференс одного фото

```powershell
python -m src.inference.predict C:\path\to\photo.jpg
```

### Демонстрация в окне

На Windows дважды щёлкните `Запустить_демо.bat`. Откроется окно, где
можно загрузить фотографию или выбрать демонстрационный кадр проекта,
запустить детекцию и показать наложение маски. По умолчанию используется
`unet_v4_hardneg_x2`; CUDA выбирается автоматически, иначе расчёт идёт
на CPU. Выходные overlay и mask сохраняются в `outputs/demo/`.

Перед показом один раз проверьте запуск и выбранное фото. На другом
компьютере сначала установите Python и зависимости по шагам ниже;
чекпоинт `models/checkpoints/best_unet_v4_hardneg_x2.pth` должен быть
в комплекте с проектом.

По умолчанию используется `unet_v4_hardneg_x2`, порог 0.40,
перекрытие патчей 25 %. Результаты — в `outputs/predictions/`:

* `*_mask.png` — бинарная маска;
* `*_overlay.png` — зелёное наложение на фото;
* `*_probability.png` — карта вероятностей;
* `*_info.json` — модель, порог, доля коррозии;
* `summary.csv` — сводка по всем файлам.

Папка и другая модель:

```powershell
python -m src.inference.predict photos\ --model unet_v4 --threshold 0.8
python -m src.inference.predict photos\ --model unet_v4_hardneg_x2
python -m src.inference.predict photo.jpg --model resnet34 --overlap 0.25
```

Список моделей: `python -m src.inference.predict --help`.

### 3. Честная оценка

Порог подбирается **только на validation**, затем фиксируется и
проверяется на test:

```powershell
# 1. Калибровка порога на Ostrava validation
python -m src.evaluation.evaluate ^
    --model unet_v4_hardneg_x2 --dataset ostrava --split validation --sweep

# 2. Финальный test Ostrava с зафиксированным порогом
python -m src.evaluation.evaluate ^
    --model unet_v4_hardneg_x2 --dataset ostrava --split test --threshold 0.40

# 3. Virginia test (другой домен, разметка неполная)
python -m src.evaluation.evaluate ^
    --model resnet34 --dataset virginia --split test --threshold 0.55
```

Скрипт считает **macro** (среднее по изображениям) и **micro**
(по всем пикселям) метрики, bootstrap-интервал, сохраняет
`summary.csv`, `per_image.csv`, `run.json` и визуализации
TP/FP/FN. Подбор порога на test запрещён без `--allow-test-sweep`.

### 4. Тесты чистой логики

```powershell
python -m unittest discover -s tests -v
```

Проверяются тайлинг, склейка патчей и метрики — без torch и без
загрузки моделей.

### 5. Обучение

```powershell
# Данные v9: Ostrava + Virginia, фон Virginia игнорируется
python -m src.datasets.prepare_dataset_v9 --virginia-mode ignore

# ResNet34 на смешанных данных
python -m src.training.train_unified ^
    --model resnet34 --virginia-ignore ^
    --train-sources ostrava,virginia --val-source ostrava ^
    --epochs 30 --batch-size 8 --amp

# Чистый baseline только на Ostrava
python -m src.training.train_unified ^
    --model resnet34 --train-sources ostrava --val-source ostrava
```

Чекпоинт выбирается по macro Dice на validation (по патчам, не по
loss). История — `outputs/training_<run>/history.csv`, веса —
`models/checkpoints/best_<run>.pth`.

Fine-tuning с существующих весов (например, чтобы добрать чистые
негативы без обучения с нуля). `75` не участвует в обучении, а
добавляется в validation: чекпоинт выбирается по Dice на нём, а не
по test:

```powershell
python -m src.training.train_unified ^
    --model resnet34 --virginia-ignore ^
    --init-from models\checkpoints\best_unet_resnet34_normalized.pth ^
    --train-sources ostrava --val-source ostrava ^
    --holdout-images 75 ^
    --oversample-images 73,74 --oversample-factor 5 ^
    --lr 1e-5 --encoder-lr 1e-6 ^
    --epochs 8 --batch-size 4 --amp --run-name resnet34_hardneg
```

Быстрый smoke-тест обучения (1 батч, 1 эпоха, без скачивания
ImageNet-весов):

```powershell
python -m src.training.train_unified ^
    --model unet_v4 --no-pretrained ^
    --epochs 1 --batch-size 2 ^
    --limit-batches 1 --limit-val-batches 1 ^
    --run-name smoke
```

## Данные

| Источник | Train / Val / Test | Разметка |
|---|---|---|
| Ostrava | 75 / 15 / 15 изображений, 2048×2048 | плотная, зелёный `[61,245,61]` |
| Virginia Tech | 396 / — / 44 | полигоны 3 классов → бинарная маска |

Из Ostrava train ничего не исключено: `73`, `74`, `75` — чистые
негативы (0 % коррозии, на фото дерево и бетон), они оставлены в
обучении как hard negatives. Из Virginia train исключены 8 пар с
несовпадающими размерами. Итоговые счётчики патчей — в таблице ниже.

`data/processed_v8` — старый датасет (бинарные маски). Он оставлен для
воспроизводимости старых экспериментов.

`data/processed_v9` — новый датасет:

* `--virginia-mode binary` — как v8;
* `--virginia-mode ignore` — фон Virginia получает значение 255 и не
  участвует в loss. Записывается в `data/processed_v9_ignore`.

Маска v9: `0` — фон, `1` — коррозия, `255` — неразмеченная область.

Текущий `data/processed_v9_ignore` содержит 5072 патча:

| Split | Ostrava | Virginia |
|---|---|---|
| train | 1200 | 2701 |
| validation | 240 | — |
| test | 240 | 691 |

48 из 1200 патчей Ostrava — чистые негативы `73`, `74`, `75`
(маска целиком нулевая). Они нужны, чтобы модель видела дерево и
бетон без коррозии.

Патчи Virginia без единого размеченного пикселя в train не
сохраняются: они не дают обучающего сигнала.

### Аудит Virginia

```powershell
python -m src.datasets.audit_virginia --split all
```

Результаты: `outputs/virginia_audit/audit.csv`, `summary.json`,
`suspicious.txt`, `contact_sheet.jpg`.

Что найдено:

* 440 изображений, среднее покрытие маски 24.3 %;
* средний IoU растрированных полигонов и PNG-маски 0.992 — геометрия
  в порядке;
* 20 изображений с покрытием меньше 1 % (почти пустая разметка);
* 8 изображений Train, у которых маска 5184×3456, а фото уменьшено
  или обрезано. Простой resize не совмещает маску с полигонами
  (IoU 0.15–0.32), поэтому пары исключены из v9;
* фон Virginia — это не «чистый металл», а в основном
  неразмеченная область. Поэтому режим `ignore` предпочтительнее.

## Модели

| Имя | Архитектура | Нормализация | Порог | Чекпоинт |
|---|---|---|---|---|
| `unet_v4_hardneg_x2` | своя U-Net v4, fine-tuned | нет | 0.40 | `best_unet_v4_hardneg_x2.pth` |
| `unet_v4` | своя U-Net baseline | нет | 0.80 | `best_unet_v4.pth` |
| `resnet34` | smp U-Net + ResNet34 | ImageNet | 0.55 | `best_unet_resnet34_normalized.pth` |
| `resnet34_unnormalized` | smp U-Net + ResNet34 | нет | 0.50 | `best_unet_resnet34.pth` |
| `unet_v8` | своя U-Net | нет | 0.90 | `best_unet_v8.pth` |
| `unet_v3b` | своя U-Net | нет | 0.50 | `best_unet_v3_b.pth` |

`unet_v4_hardneg_x2` выбрана текущей основной для Ostrava. Исходная
`unet_v4` остаётся доступна как baseline и не перезаписана.

Пороги подобраны на Ostrava validation. Для другого домена их нужно
калибровать заново. `resnet34` без ImageNet-нормализации работает
некорректно — это теперь учитывается автоматически.

## Исторические результаты

| Модель | Выборка | Порог | Dice | IoU | Precision | Recall |
|---|---|---|---|---|---|---|
| U-Net v4 | Ostrava **test**, 15 изобр. | 0.80 | 0.862 | 0.769 | 0.844 | 0.895 |
| U-Net v4 hardneg ×2 | Ostrava **validation**, 15 изобр. | 0.40 | 0.873 | 0.775 | 0.841 | 0.916 |
| U-Net v4 hardneg ×2 | Ostrava **test**, 15 изобр. | 0.40 | 0.872 | 0.781 | 0.842 | 0.942 |
| U-Net v8 | Ostrava test | 0.90 | 0.849 | 0.750 | 0.801 | 0.922 |
| ResNet34 | Ostrava **validation** | 0.55 | 0.891 | 0.812 | 0.888 | 0.903 |
| ResNet34 | Ostrava **test** | 0.55 | 0.827 | 0.737 | 0.795 | 0.920 |
| ResNet34 zero-shot | Virginia **test**, 44 изобр. | 0.55 | 0.249 | 0.160 | 0.659 | 0.182 |

Fine-tuned v4 и ResNet34 измерены новым пайплайном (edge padding,
перекрытие 25 %, склейка полного изображения, macro-среднее по
изображениям). Исторические строки v4/v8 взяты из старых patch-прогонов
и не полностью сопоставимы с ними.

Важно:

* Текущая рабочая версия для Ostrava — `unet_v4_hardneg_x2`: test macro
  Dice 0.872, 95 % CI [0.787; 0.936], micro Dice 0.877. Порог 0.40
  выбран по validation (macro Dice 0.873), test не использовался для
  выбора порога.
* Исходная v4 на новом inference-пайплайне дала validation macro Dice
  0.863 @0.85; fine-tune поднял его до 0.873 @0.40. CI перекрываются,
  поэтому улучшение небольшое и требует осторожной интерпретации.
* Честная test-цифра ResNet34: macro Dice 0.827, 95 % CI
  [0.731; 0.908], micro Dice 0.835. Порог 0.55 выбран на validation
  (там 0.891) и на test не подбирался.
* Sweep на validation дал максимум ровно на 0.55 — старый порог
  подтвердился новым пайплайном.
* 11 из 15 test-изображений дают Dice ≥ 0.89. Провал — кадры 07–10
  (Dice 0.37, 0.65, 0.64, 0.60): это студийные снимки ржавых
  предметов на деревянных досках, и модель размечает в 2–3 раза
  больше площади, принимая текстуру дерева за коррозию. Основная
  причина — таких кадров не было в обучении.
* Zero-shot на Virginia test (44 изображения, полные кадры): macro Dice
  0.249, 95 % CI [0.195; 0.314], P 0.659, R 0.182. Метрика занижена:
  фон считается отрицательным примером, хотя полигоны размечают
  только часть коррозии. Даже с этой поправкой перенос на другой
  домен слабый — нужен mixed-training.

## Что изменено

* Единый конфиг (`src/config.py`) и реестр моделей
  (`src/models/registry.py`): архитектура, чекпоинт, нормализация и
  порог больше не расходятся между скриптами.
* Единый инференс (`src/inference/predict.py`) с правильной
  нормализацией, edge-padding, перекрытием патчей и EXIF-ориентацией.
* Честная оценка (`src/evaluation/evaluate.py`): фиксированный test,
  macro/micro, bootstrap-CI, запрет подбора порога на test.
* Датасет v9 с ignore-масками и подготовкой (`prepare_dataset_v9.py`).
* Один скрипт обучения (`src/training/train_unified.py`) вместо восьми:
  AMP, scheduler, resume, балансировка источников, выбор по Dice.
* Fine-tuning с готового чекпоинта (`--init-from`), holdout-изображения
  в validation (`--holdout-images`) и oversampling сложных негативов
  (`--oversample-images`), чтобы не подбирать чекпоинт по test.
* Инференс по умолчанию в fp32: на связке torch 2.14 + CUDA 13 +
  Turing fp16-путь cuDNN даёт NaN. Обучение проверяет AMP на пробном
  батче и само отключает его при NaN.
* Исправлено чтение палитровых масок Virginia (раньше `convert("L")`
  подменял индексы классов цветами палитры).
* Ostrava `73`–`75` больше не выбрасываются: это чистые негативы
  (дерево, бетон, 0 % коррозии), которые дают модели hard-negative
  сигнал против ложных срабатываний.
* Исключены 8 битых пар Virginia с несовпадающими размерами.
* Удалён дублирующийся блок в `dataset_v8.py`.
* Добавлены `requirements.txt`, `.gitignore`, README.
* Старый `predict_external.py` оставлен как совместимая обёртка.

## Ограничения

* Test-цифры получены на 15 изображениях Ostrava — это мало, CI
  широкий (±0.09). Для более надёжной оценки нужен внешний набор.
* Текущий чекпоинт `resnet34` обучен **без** чистых негативов:
  `73`–`75` появились в датасете v9 уже после его обучения. Их
  переобучение — следующий шаг, именно оно должно убрать ложные
  срабатывания на кадрах 07–10.
* Разметка Virginia остаётся неполной. `ignore`-режим уменьшает вред
  от ложных отрицаний, но не превращает её в плотную разметку.
* Порог 0.55 не гарантирован для новых камер/условий: калибруйте на
  своей validation-выборке.
* Старые скрипты в `archive/` и `src/training/train_v*.py` не удалены:
  они полезны для истории экспериментов, но новый пайплайн их не
  использует.

## Структура

```
src/
  config.py                 пути, модели, пороги
  models/
    unet.py                 своя U-Net
    unet_resnet34.py        smp U-Net + ResNet34
    registry.py             загрузка модели по имени
  inference/
    tiling.py               патчи, перекрытие, склейка
    engine.py               препроцессинг + инференс
    predict.py              CLI для фото и папок
  evaluation/
    metrics.py              Dice/IoU/P/R, bootstrap
    evaluate.py             оценка на полных изображениях
  datasets/
    dataset_v9.py           датасет с ignore-масками
    prepare_dataset_v9.py   подготовка v9
    audit_virginia.py       аудит разметки Virginia
  training/
    train_unified.py        единое обучение
tests/
  test_core.py              тайлинг и метрики
  test_data.py              маски и подготовка патчей
```
