# Цена торга · Avito DS Bootcamp

По диалогу нужно вернуть максимальную цену, которую покупатель сам предложил или считает приемлемой. Ответом служит точный фрагмент сообщения покупателя либо `NONE`.

## Как запустить

Используйте Python 3.12 и NVIDIA GPU с CUDA. Установите зависимости и поместите выданные в задании `train.csv`, `val.csv` и `test.csv` в папку `Данные_для_кандидатов/`. Данные, прогнозы и дообученные веса хранятся локально. Базовые веса загружаются с Hugging Face.

```bash
python -m pip install -r requirements.txt
data='Данные_для_кандидатов'

python train_rubert.py --model ai-forever/ruRoberta-large \
  --data-dir "$data" --output-dir rubert_output/large --epochs 2 \
  --batch-size 1 --accumulation 16 --gradient-checkpointing --use-vertical --require-gpu

hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --local-dir rubert_output/models/qwen4
hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir rubert_output/models/qwen8

torchrun --standalone --nproc-per-node=4 train_qwen_direct.py \
  --model rubert_output/models/qwen4 --train "$data/train.csv" --val "$data/val.csv" \
  --output-dir rubert_output/qwen4 --epochs 2 --batch-size 16 --token-budget 2048

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train_qwen_direct.py --model rubert_output/models/qwen8 \
  --train "$data/train.csv" --val "$data/val.csv" --output-dir rubert_output/qwen8 \
  --epochs 2 --batch-size 16 --token-budget 2048 --frozen-embeddings-bf16

python qwen_direct.py --model rubert_output/models/qwen4 \
  --adapter rubert_output/qwen4/epoch_1/adapter --input "$data/test.csv" \
  --output-dir rubert_output/predictions/qwen4 --batch-size 16

python qwen_direct.py --model rubert_output/models/qwen8 \
  --adapter rubert_output/qwen8/epoch_2/adapter --input "$data/test.csv" \
  --output-dir rubert_output/predictions/qwen8 --frozen-embeddings-bf16

python ensemble.py --test "$data/test.csv" --large rubert_output/large/submission.csv \
  --qwen4 rubert_output/predictions/qwen4/answer.csv \
  --qwen8 rubert_output/predictions/qwen8/answer.csv --output answer.csv
```

Для обучения Qwen3‑4B на одной карте замените `torchrun --standalone --nproc-per-node=4` на `python`. Команда сборки сохраняет заголовок `chat_id,target_price`, строковые идентификаторы и одну запись на каждый диалог. Отдельный прогноз ruRoBERTa можно получить с помощью `train_rubert.py --predict-only` с теми же `--data-dir` и `--output-dir`.

Базовые модели доступны по ссылкам. [ruRoBERTa Large](https://huggingface.co/ai-forever/ruRoberta-large), [Qwen3‑4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Qwen3‑8B](https://huggingface.co/Qwen/Qwen3-8B)

## Как выбрали решение

Начали с правил для извлечения цен и CatBoost для выбора кандидата. Затем обучили ruRoBERTa Large с двумя головами. Первая определяет границы фрагмента, вторая оценивает наличие подходящей цены. Длинные переписки обрабатываются окнами с перекрытием. Обе Qwen научили с помощью QLoRA возвращать точный текст цены. Если обе Qwen дают одинаковый ответ, ансамбль использует его, включая `NONE`. При расхождении берём прогноз ruRoBERTa.

Настройки выбирали на `val.csv` из 3 621 диалога. Считали F1 по посимвольному совпадению цены отдельно в четырёх категориях и усредняли с равными весами. Модели для лучшей отправки обучили на `train.csv`, а `val.csv` использовали для выбора эпох и порога.

| Решение | Macro-F1 на `val` |
|---|---:|
| CatBoost с кандидатами разных границ | 0,7816 |
| ruRoBERTa Large | 0,8930 |
| Qwen3‑4B, эпоха 1 | 0,8926 |
| Qwen3‑8B, эпоха 1 | 0,8985 |
| Qwen на Top‑5 ruRoBERTa в спорных диалогах | 0,9061 |
| Согласие Qwen3‑4B и Qwen3‑8B с ruRoBERTa в остальных случаях | **0,9149** |

В одном диалоге из услуг покупатель назвал сумму без валюты. ruRoBERTa вернула `NONE`, а обе Qwen выбрали фрагмент с ценой, который совпал с разметкой. Такие случаи подсказали использовать согласие двух Qwen. На `val` это исправило 43 прогноза ruRoBERTa и испортило 20. F1 услуг вырос с 0,8085 до 0,8511.

Лучший результат в Stepik — **0,93159 macro-F1**. Ансамбль с ruRoBERTa и Qwen3‑4B, дообученными на `train + val`, получил 0,92276. Больше всего просели услуги, поэтому основным решением остался исходный ансамбль.
