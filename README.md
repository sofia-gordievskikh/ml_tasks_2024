# Машинное обучение СиСРТ МТУСИ, 3 курс

Темы: classical ML, computer vision, NLP.

## Задание 1.1

Дан датасет Wine из sklearn. Сравнить `LogisticRegression` и
`RandomForestClassifier` по accuracy.

Файл: `classical/classical_ml.py`.

## Задание 2.1

Дан синтетический набор изображений `1 x 16 x 16`. Обучить маленькую CNN и
вывести loss по эпохам.

Файл: `cv/simple_cnn.py`.

## Задание 3.1

Дан небольшой набор текстов с бинарными метками. Обучить baseline
`TfidfVectorizer + LogisticRegression` и вывести отчет по метрикам.

Файл: `nlp/text_baseline.py`.

## Дополнительные notebooks

Новые задания лежат в `tasks/`. В каждой папке один `task.ipynb`: внутри
условие, код решения, метрики и короткий вывод.

| N | Тема | Сложность |
|---|---|---|
| 01 | pandas clean | easy |
| 02 | train/test split | easy |
| 03 | linear regression | easy |
| 04 | logistic regression | easy |
| 05 | tree vs forest | medium |
| 06 | k-means | medium |
| 07 | PCA digits | medium |
| 08 | simple CNN | medium |
| 09 | TF-IDF text | medium |
| 10 | torch MLP | hard |
| 11 | model compare | hard |
| 12 | error analysis | hard |
