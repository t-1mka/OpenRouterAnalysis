import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates

# Общий стиль
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,

    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,

    "figure.figsize": (12, 7),
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": True,
    "grid.color": "#DDE3EA",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,

    "savefig.dpi": 300,
    "savefig.facecolor": "white"
})

# 1. ЗАГРУЗКА И ПЕРВИЧНЫЙ ОСМОТР ДАННЫХ (Pandas)
df = pd.read_csv("dataset.csv")

print("=== 1. СТРУКТУРА И ТИПЫ ДАННЫХ ===")
print(df.info())
print("\nПропущенные значения по столбцам:")
print(df.isna().sum())

# 2. ОБРАБОТКА И ПОДГОТОВКА ДАННЫХ
# Удаляем строки с пропусками и дубликаты, если они есть
df = df.dropna().drop_duplicates().copy()

# Приводим типы данных
df["date"] = pd.to_datetime(df["date"])
df["total_tokens"] = pd.to_numeric(df["total_tokens"], errors="coerce")
df = df.dropna(subset=["total_tokens"])

# Фильтрация: убираем агрегированную категорию 'other', чтобы анализировать конкретные модели
df_models = df[df["model_permaslug"].str.lower() != "other"].copy()

# Выделяем провайдера (часть до слэша) и перевод объёма в миллиарды токенов для удобства
df_models["provider"] = df_models["model_permaslug"].apply(
    lambda x: x.split("/")[0] if "/" in str(x) else "unknown"
)
df_models["tokens_bln"] = df_models["total_tokens"] / 1e9

# Сортировка по дате и убыванию объёма токенов
df_models = df_models.sort_values(by=["date", "total_tokens"], ascending=[True, False])

print(f"\nЗаписей после очистки и фильтрации 'other': {len(df_models)}")
print(f"Период анализа: с {df_models['date'].min().date()} по {df_models['date'].max().date()}")

# 3. АНАЛИЗ ДАННЫХ (NumPy + Pandas)
tokens_array = df_models["tokens_bln"].to_numpy()

print("\n=== 2. СТАТИСТИЧЕСКИЕ ПОКАЗАТЕЛИ (NumPy, млрд токенов на модель в день) ===")
print(f"Среднее значение:          {np.mean(tokens_array):.2f} млрд")
print(f"Медиана:                   {np.median(tokens_array):.2f} млрд")
print(f"Максимум за день:          {np.max(tokens_array):.2f} млрд")
print(f"Минимум за день:  {np.min(tokens_array):.2f} млрд")
print(f"Стандартное отклонение:    {np.std(tokens_array):.2f} млрд")

# Аналитическая операция 1: Топ самых популярных моделей за весь период
top_models = (
    df_models.groupby("model_permaslug")["tokens_bln"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
print("\n=== 3. ТОП-10 МОДЕЛЕЙ ПО ОБЪЁМУ ТОКЕНОВ (млрд) ===")
print(top_models.round(2))

# Аналитическая операция 2: Доли провайдеров на рынке (%)
provider_totals = (
    df_models.groupby("provider")["tokens_bln"]
    .sum()
    .sort_values(ascending=False)
)
provider_shares = (provider_totals / provider_totals.sum()) * 100
print("\n=== 4. ДОЛИ ТОП-7 ПРОВАЙДЕРОВ НА РЫНКЕ (%) ===")
print(provider_shares.head(7).round(2))

# Аналитическая операция 3: Сравнение показателей первой и второй половины периода
mid_date = df_models["date"].min() + (df_models["date"].max() - df_models["date"].min()) / 2
first_half_sum = df_models[df_models["date"] <= mid_date]["tokens_bln"].sum()
second_half_sum = df_models[df_models["date"] > mid_date]["tokens_bln"].sum()
growth_pct = ((second_half_sum - first_half_sum) / first_half_sum) * 100

print("\n=== 5. ДИНАМИКА ЗА ПЕРИОД (СРАВНЕНИЕ ПОЛОВИН ПЕРИОДА) ===")
print(f"Первая половина периода:  {first_half_sum:.2f} млрд токенов")
print(f"Вторая половина периода:  {second_half_sum:.2f} млрд токенов")
print(f"Изменение объёма:         {growth_pct:+.2f}%")

# 4. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ (Matplotlib — 3 графика в файлы)

# График 1: Столбчатая диаграмма
fig, ax = plt.subplots(figsize=(12, 7))

# Сортировка от меньшего к большему
data = top_models.sort_values(ascending=True)

# Столбцы
bars = ax.barh(
    data.index,
    data.values,
    color="#3B82F6",
    height=0.65
)

# Подписи значений
for bar, value in zip(bars, data.values):
    ax.text(
        value + data.max() * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{value:,.0f}".replace(",", " "),
        va="center",
        fontsize=9
    )

ax.set_title(
    "Топ-10 языковых моделей OpenRouter",
    loc="left",
    pad=20
)

ax.set_xlabel("Суммарный объём токенов (млрд)")
ax.set_ylabel("Модель")

ax.xaxis.set_major_formatter(
    mticker.FuncFormatter(
        lambda x, _: f"{x:,.0f}".replace(",", " ")
    )
)

ax.set_xlim(0, data.max() * 1.15)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("chart_1.png", dpi=300, bbox_inches="tight")
plt.close()
# График 2: Линейный график
top5 = provider_totals.head(5).index

daily_provider = (
    df_models[
        df_models["provider"].isin(top5)
    ]
    .pivot_table(
        index="date",
        columns="provider",
        values="tokens_bln",
        aggfunc="sum",
        fill_value=0
    )
    .sort_index()
)

colors = [
    "#2563EB",
    "#F59E0B",
    "#10B981",
    "#EF4444",
    "#8B5CF6"
]

fig, ax = plt.subplots(figsize=(13, 7))

for i, provider in enumerate(top5):
    color = colors[i % len(colors)]

    # Исходные данные — бледная линия
    ax.plot(
        daily_provider.index,
        daily_provider[provider],
        color=color,
        alpha=0.20,
        linewidth=1
    )

    # Сглаженная линия за 7 дней
    smooth = daily_provider[provider].rolling(
        window=7,
        min_periods=1
    ).mean()

    ax.plot(
        smooth.index,
        smooth.values,
        color=color,
        linewidth=2.5,
        label=provider
    )

ax.set_title(
    "Динамика потребления токенов по провайдерам",
    loc="left",
    pad=20
)

ax.set_xlabel("Дата")
ax.set_ylabel("Объём токенов (млрд)")

locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
ax.xaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(
    mdates.ConciseDateFormatter(locator)
)

ax.legend(
    title="Провайдер",
    frameon=False,
    ncol=3
)

ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("chart_2.png", dpi=300, bbox_inches="tight")
plt.close()
# График 3: Круговая диаграмма
top6 = provider_shares.head(6)

other_share = 100 - top6.sum()

pie_data = pd.concat([
    top6,
    pd.Series({"Остальные": other_share})
])

colors = [
    "#2563EB",
    "#F59E0B",
    "#10B981",
    "#EF4444",
    "#8B5CF6",
    "#64748B",
    "#CBD5E1"
]

fig, ax = plt.subplots(figsize=(10, 7))

wedges, texts, autotexts = ax.pie(
    pie_data.values,
    labels=None,
    colors=colors,
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.78,
    wedgeprops={
        "width": 0.42,
        "edgecolor": "white",
        "linewidth": 2
    }
)

# Оформление процентов
for text in autotexts:
    text.set_fontsize(10)
    text.set_fontweight("bold")
    text.set_color("#1E293B")

# Текст в центре диаграммы
ax.text(
    0, 0,
    "100%\nобъёма",
    ha="center",
    va="center",
    fontsize=18,
    fontweight="bold",
    color="#1E293B"
)

ax.set_title(
    "Распределение объёма токенов по провайдерам",
    fontsize=16,
    fontweight="bold",
    pad=20
)

# Легенда
legend_labels = [
    f"{name}: {value:.1f}%"
    for name, value in pie_data.items()
]

ax.legend(
    wedges,
    legend_labels,
    title="Провайдеры",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    frameon=False
)

plt.tight_layout()
plt.savefig("chart_3.png", dpi=300, bbox_inches="tight")
plt.close()