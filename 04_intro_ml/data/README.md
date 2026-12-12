# Источники данных

Локальные файлы обязательны для автономного запуска. Дата получения: 2026-07-17.

* **Auto MPG**, UCI, donated by Ross Quinlan; исходные измерения автомобильной экономичности. DOI: https://doi.org/10.24432/C5859H . Каталог и лицензия CC BY 4.0: https://archive.ics.uci.edu/dataset/9/auto+mpg . Оригинал: https://archive.ics.uci.edu/static/public/9/auto+mpg.zip . `auto-mpg.data`: 398 строк, mpg в милях на US gallon, масса в фунтах. `?` обозначает пропуски мощности; в семинаре используются только полные столбцы mpg и weight. Описание столбцов сохранено в `auto-mpg.names`.
* **Yacht Hydrodynamics**, UCI, Roberto Lopez (donor), Delft Ship Hydromechanics Laboratory / Delft systematic yacht hull series. DOI: https://doi.org/10.24432/C5XG7R . Каталог и лицензия CC BY 4.0: https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics . Оригинал: https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip . 308 строк, 6 входов и ответ. Цель: residuary resistance per unit weight of displacement, безразмерная величина в численной шкале источника (RR), **не сила в ньютонах**. Положение центра плавучести в шкале источника; остальные входы — безразмерные коэффициенты/отношения, включая число Фруда.

Файлы не изменены. Воспроизведение: `../.venv/bin/python data/retrieve.py` из каталога урока (требуется сеть). Контрольные суммы: `sha256sum -c SHA256SUMS` из `data/`. Лицензия: https://creativecommons.org/licenses/by/4.0/ . Изменения: только педагогический анализ, исходные файлы сохранены.

## Библиографическая атрибуция

Auto MPG: Quinlan, R. (1993). *Auto MPG*. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H .

Yacht Hydrodynamics: Gerritsma, J., Onnink, R., & Versluis, A. (1981). *Yacht Hydrodynamics*. UCI Machine Learning Repository. https://doi.org/10.24432/C5XG7R . Roberto Lopez — donor, не автор исходных измерений. Набор включает 22 формы корпуса, испытанные при нескольких скоростях (числах Фруда). Поэтому случайное разбиение проверяет интерполяцию между родственными измерениями, а не обобщение на невиданные формы корпусов.
