# Multimodal Drone RAG

Мультимодальная RAG-система для ответов на вопросы о дронах и компьютерном зрении. Объединяет текстовый поиск по документам, анализ изображений из датасета VisDrone и визуальный анализ через GPT-4o Vision.

## Пайплайн

### 1. Сбор данных (Web Scraping)
Скрапинг веб-страниц (Wikipedia, ArXiv, CVF и др.) по тематике дронов, object detection и computer vision. HTML очищается от разметки, ссылок и служебных секций, результат сохраняется в текстовые файлы в директории `data/`.

### 2. Текстовый RAG
Загруженные документы индексируются через LlamaIndex в векторный индекс с эмбеддингами OpenAI. По пользовательскому запросу выполняется семантический поиск по `top-k` релевантных чанков и генерация ответа через LLM.

### 3. Мультимодальный RAG (VisDrone)
Датасет VisDrone загружается из Deep Lake. Для каждого изображения текстовые метки (labels) индексируются в векторное хранилище. По запросу находится наиболее релевантное изображение, на нём отрисовываются bounding boxes для целевого объекта.

### 4. Vision-анализ
Аннотированное изображение с bounding boxes кодируется в base64 и отправляется в GPT-4o Vision для детального анализа содержимого.

### 5. Метрики качества
Cosine similarity между запросом и ответами (текстовым и мультимодальным) вычисляется через sentence-transformers (`all-MiniLM-L6-v2`). Выводится комбинированная оценка качества RAG-системы.

## Стек технологий

| Компонент | Технология |
|---|---|
| Язык | Python 3.10 |
| LLM | OpenAI GPT-4o |
| RAG-фреймворк | LlamaIndex |
| Векторное хранилище | Deep Lake (Activeloop) |
| Эмбеддинги | OpenAI Embeddings, Sentence Transformers |
| Web Scraping | Requests, BeautifulSoup4 |
| Обработка изображений | Pillow |
| Метрики | scikit-learn (cosine similarity) |
| Данные | pandas, NumPy |

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Настройка

Создайте файл `.env` в корне проекта:

```
OPENAI_API_KEY=your_openai_key
OPENAI_BASE_URL=https://api.openai.com/v1
ACTIVELOOP_TOKEN=your_activeloop_token
DATA_DIR=./data
```

## Запуск

```bash
python main.py
```

При первом запуске будет выполнен скрапинг данных в директорию `data/`. При последующих запусках используются уже сохранённые файлы.
