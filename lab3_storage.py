"""Лабораторная работа 3. Pandas: хранение данных: CSV, JSON, Parquet, HDF5.

Шесть задач по конспекту "Pandas. Хранение данных":
  1. Подготовка тестового набора данных
  2. CSV: запись с индексом и без, типы после чтения, параметры чтения
  3. JSON: ориентации, вложенные структуры, json_normalize
  4. Parquet: сжатие, размеры, скорость чтения, выборочные столбцы
  5. HDF5: несколько объектов в одном файле, форматы fixed/table, запрос where
  6. Итоговое сравнение форматов и выводы

Замеры размера и скорости делаются на увеличенной копии таблицы
(100 000 строк): на 12 строках время чтения состоит из накладных расходов
вызова, а не из свойств формата.

Все файлы пишутся в каталог out/ рядом со скриптом.

Запуск:
    pip install -r requirements.txt
    python lab3_storage.py
"""

import sys
import timeit
from pathlib import Path

import numpy as np
import pandas as pd

LINE = "=" * 70

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out"
DATA_DIR = BASE_DIR / "data"

N_ROWS = 100_000
REPEAT_BIG = 3


if (sys.stdout.encoding or "").lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def has_module(name):
    """Проверяет, установлен ли модуль (pyarrow для Parquet, tables для HDF5)."""
    try:
        __import__(name)
    except ImportError:
        return False
    return True


HAS_PYARROW = has_module("pyarrow")
HAS_TABLES = has_module("tables")


def section(title):
    print()
    print(LINE)
    print(title)
    print(LINE)


def fmt_size(num_bytes):
    """Размер в байтах в человекочитаемом виде."""
    num_bytes = float(num_bytes)
    if num_bytes < 1024:
        return f"{num_bytes:.0f} Б"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} КБ"
    return f"{num_bytes / 1024 ** 2:.2f} МБ"


def fmt_num(number):
    """Число с пробелом между разрядами: 100000 -> '100 000'."""
    return f"{number:,}".replace(",", " ")


def how_much_smaller(base, other):
    """Насколько other меньше base, в том числе когда other больше."""
    if other < base:
        ratio = base / other
        if ratio < 1.15:
            return f"на {(1 - other / base):.0%} меньше"
        return f"в {ratio:.1f}x меньше"
    return f"на {(other / base - 1):.0%} больше"


def how_much_faster(slow, fast):
    """Во сколько раз быстрее fast относительно slow."""
    if fast < slow:
        ratio = slow / fast
        if ratio < 1.15:
            return f"на {(1 - fast / slow):.0%} быстрее"
        return f"в {ratio:.1f}x быстрее"
    ratio = fast / slow
    if ratio < 1.15:
        return f"на {(ratio - 1):.0%} медленнее"
    return f"в {ratio:.1f}x медленнее"


def best_time(func, repeat=5):
    """Лучшее время одного вызова func в секундах (аналог %timeit)."""
    return min(timeit.repeat(func, number=1, repeat=repeat))


def raw_snippet(path, limit=200):
    """Первые limit символов файла в одну строку, чтобы увидеть структуру."""
    text = Path(path).read_text(encoding="utf-8")
    text = text.replace("\n", " ").replace("\r", " ")
    while "  " in text:
        text = text.replace("  ", " ")
    return text[:limit] + ("..." if len(text) > limit else "")


def dtypes_table(left, right, left_name="до", right_name="после"):
    """Таблица сравнения типов двух DataFrame по столбцам."""
    return pd.DataFrame(
        {
            left_name: left.dtypes.astype(str),
            right_name: right.dtypes.astype(str),
        }
    )


def make_large(df, n=N_ROWS):
    """Увеличенная копия таблицы: те же столбцы, много строк, разные значения."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "id": np.arange(1, n + 1, dtype="int64"),
            "name": [f"Сотрудник {i}" for i in range(n)],
            "age": rng.integers(22, 60, n),
            "salary": rng.integers(50_000, 200_001, n),
            "department": rng.choice(df["department"].to_numpy(), n),
            "hiredate": pd.to_datetime("2016-01-01")
            + pd.to_timedelta(rng.integers(0, 3000, n), unit="D"),
            "is_active": rng.random(n) > 0.2,
        }
    )


def task1():
    section("Задача 1. Подготовка тестового набора данных")

    df = pd.DataFrame(
        {
            "id": list(range(1, 13)),
            "name": [
                "Иванов Алексей",
                "Петрова Мария",
                "Смирнов Дмитрий",
                "Кузнецов Игорь",
                "Соколова Анна",
                "Попов Сергей",
                "Лебедева Ольга",
                "Козлов Артём",
                "Новикова Екатерина",
                "Морозов Павел",
                "Волкова Ирина",
                "Зайцев Никита",
            ],
            "age": [34, 28, 41, 45, 26, 52, 38, 31, 29, 47, 36, 24],
            "salary": [
                120000, 72000, 98000, 85000, 78000, 95000,
                70000, 64000, 61000, 99000, 74000, 105000,
            ],
            "department": [
                "IT", "IT", "IT", "Аналитика", "Аналитика", "HR",
                "Продажи", "Продажи", "Продажи", "Финансы", "Финансы", "IT",
            ],
            "hiredate": pd.to_datetime(
                [
                    "2019-03-12", "2020-07-01", "2018-11-23", "2021-02-15",
                    "2022-09-05", "2023-01-16", "2019-06-10", "2020-12-01",
                    "2021-04-20", "2017-08-14", "2022-03-28", "2016-05-30",
                ]
            ),
            "is_active": [
                True, True, False, True, True, False,
                True, True, False, True, True, True,
            ],
        }
    )

    print("1.1 Создан DataFrame со всеми столбцами из задания:")
    print(df.to_string(index=False))

    print("\n1.2 Типы столбцов:")
    print(df.dtypes.to_string())

    print("\n1.3 Память, которую занимает таблица:")
    memory = int(df.memory_usage(deep=True).sum())
    print(f"    всего: {fmt_size(memory)} на {len(df)} строк и {df.shape[1]} столбцов")
    print("    (salary как int64, hiredate как datetime64, is_active как bool)")

    return df


def task2(df, large):
    section("Задача 2. CSV: запись и чтение")

    csv_index = OUT_DIR / "employees_index.csv"
    csv_plain = OUT_DIR / "employees.csv"

    df.to_csv(csv_index)
    df.to_csv(csv_plain, index=False)

    size_index = csv_index.stat().st_size
    size_plain = csv_plain.stat().st_size

    print("2.1 Один и тот же DataFrame записан двумя способами:")
    print(f"    {csv_index.name:<22} {fmt_size(size_index):>9}  (с индексом)")
    print(f"    {csv_plain.name:<22} {fmt_size(size_plain):>9}  (index=False)")
    print(f"    index=False: {how_much_smaller(size_index, size_plain)} по размеру")
    print("    Причина: pandas дописывает безымянный столбец с номерами строк.")
    print("    В аналитике индекс почти всегда лишний: он дублирует id.")

    back = pd.read_csv(csv_plain)
    print("\n2.2 Файл прочитан обратно без подсказок. Сравнение типов:")
    print(dtypes_table(df, back).to_string())
    print(f"\n    hiredate был datetime64, а стал {back['hiredate'].dtype}: "
          "CSV не хранит типы.")
    print(f"    is_active вернулся как {back['is_active'].dtype}, "
          "потому что в файле лежат True/False, и pandas угадал тип.")
    print("    Часть типов pandas восстанавливает сам, а дату и категории нужно")
    print("    задавать параметрами чтения.")

    large_csv = OUT_DIR / "employees_large.csv"
    large.to_csv(large_csv, index=False)
    print(f"\n2.3 Параметры чтения на таблице {fmt_num(len(large))} строк "
          f"({fmt_size(large_csv.stat().st_size)} в CSV):")

    dtypes = {"id": "int32", "age": "int8", "salary": "int32", "is_active": "bool"}
    columns = ["id", "name", "salary", "is_active"]
    variants = {
        "обычное чтение": lambda: pd.read_csv(large_csv),
        "dtype + parse_dates": lambda: pd.read_csv(
            large_csv, dtype=dtypes, parse_dates=["hiredate"]
        ),
        "usecols (4 столбца)": lambda: pd.read_csv(
            large_csv,
            usecols=columns,
            dtype={"id": "int32", "salary": "int32", "is_active": "bool"},
        ),
    }
    if HAS_PYARROW:
        variants["engine='pyarrow'"] = lambda: pd.read_csv(large_csv, engine="pyarrow")

    print(f"    {'способ':<22} {'время':>10} {'память':>10}")
    results = {}
    for title, reader in variants.items():
        elapsed = best_time(reader, repeat=REPEAT_BIG)
        frame = reader()
        memory = int(frame.memory_usage(deep=True).sum())
        results[title] = (elapsed, memory, frame)
        print(f"    {title:<22} {elapsed * 1000:>7.1f} мс {fmt_size(memory):>10}")

    plain_time, plain_memory, _ = results["обычное чтение"]
    typed_time, typed_memory, typed_frame = results["dtype + parse_dates"]
    part_time, part_memory, _ = results["usecols (4 столбца)"]

    print("\n    dtype + parse_dates восстанавливает hiredate и ужимает числа:")
    print(f"        время {how_much_faster(plain_time, typed_time)} (добавился разбор "
          f"даты), память {how_much_smaller(plain_memory, typed_memory)}")
    print(f"    usecols не читает лишние столбцы: {how_much_faster(plain_time, part_time)}, "
          f"память {how_much_smaller(plain_memory, part_memory)}")
    if HAS_PYARROW:
        arrow_time, arrow_memory, _ = results["engine='pyarrow'"]
        print(f"    engine='pyarrow': {how_much_faster(plain_time, arrow_time)}, "
              "это основной ускоритель чтения CSV, но памяти нужно "
              f"{how_much_smaller(plain_memory, arrow_memory)}.")
    print("\n    Вывод: dtype и usecols берегут память (меньше столбцов и разрядность),")
    print("    а скорость чтения CSV сильнее всего поднимает движок pyarrow.")
    print("\n    Типы после dtype + parse_dates:")
    print(dtypes_table(large, typed_frame).to_string(header=False))

    orders_path = DATA_DIR / "orders.csv"
    if orders_path.exists():
        print("\n2.4 Проверка на реальном файле data/orders.csv (30 строк заказов):")
        naive = pd.read_csv(orders_path)
        print(f"    прочитано: {naive.shape[0]} строк, {naive.shape[1]} столбцов, "
              f"{fmt_size(int(naive.memory_usage(deep=True).sum()))}")
        print("    первые три строки:")
        print(naive.head(3).to_string())

        columns = ["order_id", "client", "city", "order_date", "qty", "price", "status"]
        small_dtypes = {
            "order_id": "int32",
            "qty": "int16",
            "price": "float32",
            "status": "category",
        }
        typed_orders = pd.read_csv(
            orders_path, usecols=columns, dtype=small_dtypes, parse_dates=["order_date"]
        )
        memory_typed = int(typed_orders.memory_usage(deep=True).sum())
        memory_naive = int(naive.memory_usage(deep=True).sum())
        print(f"\n    usecols + dtype + parse_dates: память {fmt_size(memory_typed)} "
              f"вместо {fmt_size(memory_naive)} "
              f"({how_much_smaller(memory_naive, memory_typed)});")
        print("    типы выбранных столбцов:")
        print(typed_orders.dtypes.to_string())
        print("    На 30 строках выигрыша по времени нет: файл слишком мал, "
              "разница тонет в накладных расходах.")

        print("\n    В файле есть грязные значения (' Ivan Petrov ', ' electronics '):")
        cleaned = typed_orders.assign(
            client=typed_orders["client"].str.strip().str.title(),
            city=typed_orders["city"].str.strip().str.title(),
        )
        print(cleaned[["order_id", "client", "city"]].head(3).to_string(index=False))
        print("    CSV не хранит типы и не чистит текст, это работа кода после чтения.")
    else:
        print("\n2.4 Файл data/orders.csv не найден, пример с реальным CSV пропущен.")

    return df


def task3(df):
    section("Задача 3. JSON: работа с вложенными структурами")

    nested = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Иванов Алексей", "Петрова Мария", "Смирнов Дмитрий", "Соколова Анна"],
            "department": ["IT", "IT", "Аналитика", "Аналитика"],
            "skills": [
                ["python", "sql"],
                ["python", "airflow", "sql"],
                ["excel", "sql"],
                ["python", "spark"],
            ],
            "address": [
                {"city": "Москва", "zip": "101000"},
                {"city": "Санкт-Петербург", "zip": "190000"},
                {"city": "Казань", "zip": "420000"},
                {"city": "Новосибирск", "zip": "630000"},
            ],
        }
    )

    print("3.1 DataFrame с вложенными столбцами skills (список) и address (словарь):")
    print(nested.to_string(index=False))

    orientations = ("records", "columns", "index", "split")
    paths = {}
    print("\n3.2 Запись в JSON в четырёх ориентациях:")
    print(f"    {'ориентация':<12} {'размер':>9}")
    for orient in orientations:
        path = OUT_DIR / f"nested_{orient}.json"
        nested.to_json(path, orient=orient, force_ascii=False,
                       date_format="iso", indent=2)
        paths[orient] = path
        print(f"    {orient:<12} {fmt_size(path.stat().st_size):>9}")

    print("\n3.3 Как выглядит начало каждого файла:")
    for orient in orientations:
        print(f"    {orient}:")
        print(f"        {raw_snippet(paths[orient], 180)}")

    print("\n    records: массив объектов, так отдают данные API.")
    print("    columns: имена столбцов записаны один раз, поэтому на маленькой")
    print("    таблице файл даже меньше records; на тысячах строк records обычно")
    print("    компактнее, потому что не повторяет имена полей в каждой записи.")
    print("    index: те же объекты, но сгруппированы по индексу строки.")
    print("    split: отдельно columns, index и data, самый многословный, зато")
    print("    форму таблицы можно восстановить точно.")

    records = pd.read_json(paths["records"], orient="records")
    print("\n3.4 Файл records прочитан обратно:")
    print(records.to_string(index=False))

    print("\n    Разворачиваю список skills в строки через json_normalize:")
    skills = pd.json_normalize(
        records.to_dict("records"),
        record_path="skills",
        meta=["id", "name"],
        meta_prefix="employee_",
    )
    print(skills.to_string(index=False))

    print("\n    Разворачиваю вложенный address в столбцы address.city / address.zip:")
    flat = pd.json_normalize(records.to_dict("records"))
    print(flat[["id", "name", "address.city", "address.zip"]].to_string(index=False))

    print("\n    Итог: JSON хранит иерархию (списки и словари) как есть, но после")
    print("    чтения вложенность приходится разворачивать вручную.")
    print("    Типы здесь не сохраняются: все значения в JSON бестиповые.")

    return df


def task4(df, large):
    section("Задача 4. Parquet: колоночный формат для аналитики")

    if not HAS_PYARROW:
        print("Для Parquet нужен pyarrow:  pip install pyarrow")
        print("Задача 4 пропущена.")
        return None

    print(f"Замеры на таблице {fmt_num(len(large))} строк.")

    sizes = {}
    print("\n4.1 Один DataFrame, три алгоритма сжатия:")
    print(f"    {'сжатие':<9} {'размер':>9} {'запись':>10}")
    for compression in ("snappy", "gzip", "brotli"):
        path = OUT_DIR / f"employees_{compression}.parquet"
        elapsed = best_time(
            lambda: large.to_parquet(path, compression=compression, index=False),
            repeat=REPEAT_BIG,
        )
        sizes[compression] = path.stat().st_size
        print(f"    {compression:<9} {fmt_size(sizes[compression]):>9} "
              f"{elapsed * 1000:>8.1f} мс")

    snappy_path = OUT_DIR / "employees_snappy.parquet"
    snappy_size = sizes["snappy"]

    large_csv = OUT_DIR / "employees_large.csv"
    csv_size = large_csv.stat().st_size
    print("\n4.2 Сравнение с CSV (те же строки):")
    print(f"    CSV            {fmt_size(csv_size):>9}")
    print(f"    Parquet snappy {fmt_size(snappy_size):>9}")
    print(f"    Parquet {how_much_smaller(csv_size, snappy_size)}: колоночное "
          "хранение и сжатие однотипных значений внутри столбца.")
    print("    На нескольких строках Parquet наоборот больше CSV: у формата есть")
    print("    фиксированная служебная часть (схема, метаданные), она не зависит")
    print("    от числа строк и с ростом таблицы перестаёт быть заметной.")

    t_csv = best_time(
        lambda: pd.read_csv(large_csv, parse_dates=["hiredate"]), repeat=REPEAT_BIG
    )
    t_parquet = best_time(lambda: pd.read_parquet(snappy_path), repeat=REPEAT_BIG)
    print(f"\n4.3 Время чтения (лучшее из {REPEAT_BIG} запусков):")
    print(f"    CSV + parse_dates: {t_csv * 1000:>7.1f} мс")
    print(f"    Parquet:           {t_parquet * 1000:>7.1f} мс")
    print(f"    Parquet {how_much_faster(t_csv, t_parquet)}: не нужно разбирать "
          "текст и угадывать типы.")

    columns = ["id", "salary"]
    t_full = best_time(lambda: pd.read_parquet(snappy_path), repeat=REPEAT_BIG)
    t_part = best_time(
        lambda: pd.read_parquet(snappy_path, columns=columns), repeat=REPEAT_BIG
    )
    part = pd.read_parquet(snappy_path, columns=columns)
    full = pd.read_parquet(snappy_path)
    print("\n4.4 Выборочное чтение столбцов (column pruning):")
    print(f"    {'все столбцы':<24} {t_full * 1000:>7.1f} мс, "
          f"{fmt_size(int(full.memory_usage(deep=True).sum()))}")
    print(f"    {'только ' + ', '.join(columns):<24} {t_part * 1000:>7.1f} мс, "
          f"{fmt_size(int(part.memory_usage(deep=True).sum()))}")
    print(f"    {how_much_faster(t_full, t_part)}: читаются только нужные "
          "колоночные блоки, остальные не трогаются.")
    print("    У CSV такой возможности нет: он всегда разбирает файл целиком.")

    small_path = OUT_DIR / "employees_small.parquet"
    df.to_parquet(small_path, index=False)
    restored = pd.read_parquet(small_path)
    print("\n4.5 Типы после Parquet (проверка, что формат их хранит):")
    print(dtypes_table(df, restored).to_string())
    print(f"    таблицы идентичны: {df.equals(restored)} "
          "(типы и datetime на месте, в отличие от CSV)")

    return snappy_path


def task5(df, large):
    section("Задача 5. HDF5: несколько объектов в одном файле")

    if not HAS_TABLES:
        print("Для HDF5 нужен PyTables:  pip install tables")
        print("Задача 5 пропущена.")
        return None

    summary = (
        df.groupby("department", as_index=False)
        .agg(employees=("id", "count"), avg_salary=("salary", "mean"))
        .round(1)
    )

    fixed_path = OUT_DIR / "employees_fixed.h5"
    table_path = OUT_DIR / "employees_table.h5"

    df.to_hdf(fixed_path, key="employees", format="fixed", mode="w")
    summary.to_hdf(fixed_path, key="dept_summary", format="fixed")

    df.to_hdf(table_path, key="employees", format="table", mode="w", data_columns=True)
    summary.to_hdf(table_path, key="dept_summary", format="table", data_columns=True)

    print("5.1 В каждый файл записаны два DataFrame под разными ключами:")
    with pd.HDFStore(fixed_path, mode="r") as store:
        print("    employees_fixed.h5  ключи:", store.keys())
    with pd.HDFStore(table_path, mode="r") as store:
        print("    employees_table.h5  ключи:", store.keys())

    one = pd.read_hdf(table_path, key="dept_summary")
    print("\n5.2 Чтение только одного объекта по ключу 'dept_summary':")
    print(one.to_string(index=False))
    print("    Второй объект (таблица сотрудников) при этом не читается, в этом")
    print("    смысл иерархического контейнера: один файл вместо набора.")

    big_fixed = OUT_DIR / "large_fixed.h5"
    big_table = OUT_DIR / "large_table.h5"
    big_table_zlib = OUT_DIR / "large_table_zlib.h5"

    t_fixed = best_time(
        lambda: large.to_hdf(big_fixed, key="employees", format="fixed", mode="w"),
        repeat=REPEAT_BIG,
    )
    t_table = best_time(
        lambda: large.to_hdf(big_table, key="employees", format="table", mode="w",
                             data_columns=True),
        repeat=REPEAT_BIG,
    )
    t_table_zlib = best_time(
        lambda: large.to_hdf(big_table_zlib, key="employees", format="table", mode="w",
                             data_columns=True, complevel=9, complib="zlib"),
        repeat=REPEAT_BIG,
    )

    sizes = {
        "fixed": big_fixed.stat().st_size,
        "table": big_table.stat().st_size,
        "table + zlib": big_table_zlib.stat().st_size,
    }
    print(f"\n5.3 Форматы fixed и table на таблице {fmt_num(len(large))} строк:")
    print(f"    {'формат':<13} {'размер':>9} {'запись':>10}   where")
    for label, size, elapsed in (
        ("fixed", sizes["fixed"], t_fixed),
        ("table", sizes["table"], t_table),
        ("table + zlib", sizes["table + zlib"], t_table_zlib),
    ):
        where = "да" if label.startswith("table") else "нет"
        print(f"    {label:<13} {fmt_size(size):>9} {elapsed * 1000:>8.1f} мс   {where}")

    small_fixed_size = fixed_path.stat().st_size
    small_table_size = table_path.stat().st_size
    print(f"\n    На {len(df)} строках файлы выглядят странно: fixed "
          f"{fmt_size(small_fixed_size)} против table {fmt_size(small_table_size)}.")
    print("    Причина в pandas 3: строковые столбцы пишутся в fixed как vlen-массивы")
    print("    с запасом по размеру, и этот запас не зависит от числа строк -")
    print("    на большой таблице он растворяется (см. таблицу выше).")
    print("    Главное различие форматов не в размере, а в возможностях: table")
    print("    умеет where и дозапись, а fixed поддерживает только чтение целиком.")

    print("\n5.4 Запрос where к таблице (читаются только подходящие строки):")
    print("    pd.read_hdf(path, 'employees', where=\"id == 99999\")")
    t_where = best_time(
        lambda: pd.read_hdf(big_table, key="employees", where="id == 99999"),
        repeat=REPEAT_BIG,
    )
    t_full = best_time(lambda: pd.read_hdf(big_table, key="employees"),
                       repeat=REPEAT_BIG)
    found = pd.read_hdf(big_table, key="employees", where="id == 99999")
    print(f"        полное чтение таблицы: {t_full * 1000:>7.1f} мс")
    print(f"        чтение с фильтром:     {t_where * 1000:>7.1f} мс "
          f"({how_much_faster(t_full, t_where)})")
    print(f"        найдено строк: {len(found)} из {fmt_num(len(large))}, "
          "остальные блоки не читались.")

    print("    Ещё пример: выборка по диапазону зарплат:")
    high = pd.read_hdf(big_table, key="employees", where="salary > 198000")
    print(f"        salary > 198000: {len(high)} строк, первые три:")
    print(high[["id", "name", "salary"]].head(3).to_string(index=False))

    large_csv = OUT_DIR / "employees_large.csv"
    csv_size = large_csv.stat().st_size
    print("\n5.5 Размеры файлов на одной и той же таблице:")
    print(f"    CSV            {fmt_size(csv_size):>9}")
    print(f"    {'HDF5 fixed':<15} {fmt_size(sizes['fixed']):>9}  "
          f"({how_much_smaller(csv_size, sizes['fixed'])} по сравнению с CSV)")
    print(f"    {'HDF5 table':<15} {fmt_size(sizes['table']):>9}  "
          f"({how_much_smaller(csv_size, sizes['table'])} по сравнению с CSV)")
    print(f"    {'HDF5 table+zlib':<15} {fmt_size(sizes['table + zlib']):>9}  "
          f"({how_much_smaller(csv_size, sizes['table + zlib'])} по сравнению с CSV)")
    print("    Без сжатия HDF5 места не экономит: это контейнер с служебными")
    print("    структурами. Зато включается сжатие (complevel/complib) и в том же")
    print("    файле можно держать несколько таблиц и массивов.")
    print("    Минусы: нужен PyTables и файл небезопасен для недоверенных данных -")
    print("    внутри может лежать произвольный код (pickle).")

    return table_path


def task6(large):
    section("Задача 6. Итоговое сравнение форматов")

    print(f"Все замеры на таблице {fmt_num(len(large))} строк, лучшее из "
          f"{REPEAT_BIG} запусков.")

    rows = []

    def add_row(fmt, path, write, read, types, nested):
        rows.append(
            {
                "формат": fmt,
                "размер": path.stat().st_size,
                "запись, мс": write * 1000,
                "чтение, мс": read * 1000,
                "типы": types,
                "вложенность": nested,
            }
        )

    csv_path = OUT_DIR / "report.csv"
    t_csv_w = best_time(lambda: large.to_csv(csv_path, index=False), repeat=REPEAT_BIG)
    t_csv_r = best_time(
        lambda: pd.read_csv(csv_path, parse_dates=["hiredate"]), repeat=REPEAT_BIG
    )
    add_row("CSV", csv_path, t_csv_w, t_csv_r, "нет", "нет")

    json_path = OUT_DIR / "report.json"
    t_json_w = best_time(
        lambda: large.to_json(json_path, orient="records", force_ascii=False,
                              date_format="iso"),
        repeat=REPEAT_BIG,
    )
    t_json_r = best_time(
        lambda: pd.read_json(json_path, orient="records"), repeat=REPEAT_BIG
    )
    add_row("JSON", json_path, t_json_w, t_json_r, "нет", "да")

    if HAS_PYARROW:
        for compression in ("snappy", "gzip"):
            path = OUT_DIR / f"report_{compression}.parquet"
            t_write = best_time(
                lambda: large.to_parquet(path, compression=compression, index=False),
                repeat=REPEAT_BIG,
            )
            t_read = best_time(lambda: pd.read_parquet(path), repeat=REPEAT_BIG)
            add_row(f"Parquet ({compression})", path, t_write, t_read, "да", "частично")

    if HAS_TABLES:
        for label, fmt in (("HDF5 fixed", "fixed"), ("HDF5 table", "table")):
            path = OUT_DIR / f"report_{fmt}.h5"
            t_write = best_time(
                lambda: large.to_hdf(path, key="employees", format=fmt, mode="w",
                                     data_columns=(fmt == "table")),
                repeat=REPEAT_BIG,
            )
            t_read = best_time(
                lambda: pd.read_hdf(path, key="employees"), repeat=REPEAT_BIG
            )
            add_row(label, path, t_write, t_read, "да", "частично")

    report = pd.DataFrame(rows)
    report["размер"] = report["размер"].map(fmt_size)
    for column in ("запись, мс", "чтение, мс"):
        report[column] = report[column].round(1)

    print("\n6.1/6.2 Сводная таблица по всем форматам:")
    print(report.to_string(index=False))

    missing = [
        name
        for name, installed in (("Parquet", HAS_PYARROW), ("HDF5", HAS_TABLES))
        if not installed
    ]
    if missing:
        print(f"\n    Без библиотек в таблицу не попали: {', '.join(missing)} "
              "(pip install -r requirements.txt).")

    print("\n6.3 Выводы:")
    print("    - Для аналитики: Parquet, самый компактный и быстрый на чтение,")
    print("      хранит типы и умеет читать только нужные столбцы.")
    print("    - Для обмена данными: CSV и JSON, открываются любым языком и")
    print("      руками, но теряют типы и раздуваются на больших объёмах.")
    print("    - Для научных расчётов: HDF5, несколько объектов в одном файле,")
    print("      произвольный доступ и запросы where, сжатие включается опцией.")
    print("    - Строки JSON: самый медленный вариант, иерархия и текстовый")
    print("      формат дороже всего при чтении.")
    print("    - Чем больше данных, тем сильнее разрыв: разбор текста стоит")
    print("      дороже, чем чтение готовых колоночных блоков, а у CSV и JSON")
    print("      фиксированная структура повторяется в каждой строке.")


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print(LINE)
    print("Лабораторная работа 3. Pandas: хранение данных")
    print(LINE)
    print(f"pandas {pd.__version__}, каталог для файлов: {OUT_DIR}")
    print(f"pyarrow (Parquet): {'есть' if HAS_PYARROW else 'нет'}, "
          f"tables (HDF5): {'есть' if HAS_TABLES else 'нет'}")
    if not (HAS_PYARROW and HAS_TABLES):
        print("Для полного прогона: pip install -r requirements.txt")

    df = task1()
    large = make_large(df)
    print(f"\nДля замеров подготовлена увеличенная копия: {fmt_num(len(large))} строк, "
          f"{int(large.memory_usage(deep=True).sum()) / 1e6:.1f} МБ в памяти.")

    task2(df, large)
    task3(df)
    task4(df, large)
    task5(df, large)
    task6(large)

    print()
    print(LINE)
    print("Лабораторная работа выполнена.")
    print(LINE)


if __name__ == "__main__":
    main()
