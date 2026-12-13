## Гибридная архитектура решения

В основе решения лежит Extractive QA на базе **ruRoBERTa-large** с категориальной специализацией и выборочным применением **DeepSeek**.

Для Goods, Realty и Transport используется стандартный QA-пайплайн. Для Services исследована дополнительная LLM-ветка, предназначенная для извлечения пропущенных цен и семантической верификации предсказаний.

```mermaid
flowchart TD
    A["Input Dialogues"] --> B{"Category Router"}
    B --> C["Goods / Realty / Transport"]
    B --> D["Services"]

    C --> E["ruRoBERTa-large QA"]
    D --> F["Fine-tuned Services QA"]

    F --> G{"Candidate Selection"}
    G -->|Standard case| H["QA Prediction"]
    G -->|Complex case| I["DeepSeek Extractor"]

    I --> J["Span & Role Validation"]
    J --> K["DeepSeek Semantic Verifier"]
    K --> L{"Accept correction?"}

    L -->|Yes| M["Refined Prediction"]
    L -->|No| H

    E --> N["Prediction Aggregation"]
    H --> N
    M --> N
    N --> O["answer.csv"]

    style E fill:#2563eb,color:#fff
    style F fill:#2563eb,color:#fff
    style I fill:#7c3aed,color:#fff
    style K fill:#7c3aed,color:#fff
    style J fill:#0891b2,color:#fff
    style O fill:#15803d,color:#fff
```

### Automated LLM Verification

Целевая архитектура LLM-ветки включает следующие компоненты:

| Компонент | Назначение |
|---|---|
| Category Router | Применение DeepSeek исключительно к Services |
| Candidate Selector | Отбор сложных и потенциально ошибочных предсказаний |
| DeepSeek Extractor | Извлечение альтернативного ответа |
| Span Validator | Проверка точного совпадения с исходным текстом |
| Role Validator | Проверка принадлежности цены покупателю |
| Semantic Verifier | Семантическая проверка денежного предложения |
| Decision Module | Принятие или отклонение корректировки |
| Fallback | Сохранение исходного QA-ответа |

Основная идея заключается в разделении извлечения цены и проверки её семантической корректности. Такой подход позволяет использовать возможности LLM, сохраняя устойчивость специализированной QA-модели.

### Результаты экспериментов с LLM

| Метод | Services Validation F1 |
|---|---:|
| QA baseline | 0.8125 |
| DeepSeek на всех Services | 0.7407 |
| QA + Selective DeepSeek | **0.8283** |
| BERT Candidate Classifier | 0.6737 |
| QA + BERT | 0.7925 |
| QA + BERT + DeepSeek Verifier | 0.8247 |

Выборочное применение LLM показало более высокое качество по сравнению с обработкой всей категории.

Историческая отправка с результатом **macro-F1 = 0.90498** включает девять корректировок Services, полученных в ходе работы с DeepSeek и проверенных вручную.

Выборочное извлечение и автоматическая LLM-верификация исследованы в отдельных экспериментах. Их объединение в единый автоматический inference pipeline является следующим этапом разработки.
