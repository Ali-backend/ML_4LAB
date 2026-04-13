import os
import zipfile
import warnings
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

INPUT_PATH = "Уровень цифровой тревожности.csv"
PLOTS_DIR = "outputs/plots"
TABLES_DIR = "outputs/tables"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11


def load_dataset(path: str) -> pd.DataFrame:
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            csv_names = [n for n in names if n.lower().endswith(".csv")]
            if not csv_names:
                raise FileNotFoundError("В архиве не найден CSV-файл.")
            data = zf.read(csv_names[0])
            return pd.read_csv(BytesIO(data), encoding="utf-8-sig")
    return pd.read_csv(path, encoding="utf-8-sig")


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "Отметка времени": "timestamp",
        "Ваш возраст ": "age",
        "Ваш пол": "gender",
        "Вам нравится ваша профессия?": "profession_like",
        "Ваш интерес к ML? Оцените от 1 до 5": "ml_interest",
        "Насколько вы боитесь, что через 5-10 лет нейросети сделают вашу будущую профессию ненужной?": "fear_replaced",
        "Чувствуете ли вы давление из-за того, что ИИ выполняет базовые задачи (написание кода, перевод, дизайн) быстрее вас?": "pressure_from_ai",
        "Появлялось ли у вас чувство бессмысленности изучения теории, так как «ИИ всё равно знает это лучше»?": "theory_meaninglessness",
        "Насколько некомфортно вы будете себя чувствовать, если завтра запретят использование ChatGPT/Copilot в учебе?": "ai_dependency",
        "Как вы оцениваете свою способность написать алгоритм средней сложности без подсказок ИИ?": "self_coding_skill",
        "Насколько хорошо вы понимаете, как работает код, который генерирует для вас нейросеть?": "code_understanding",
        "Сколько реальных программных проектов (даже маленьких) вы реализовали за последний год? (Число)": "projects_last_year",
        "Часто ли вы беретесь за задачи, решение которых нельзя просто скопировать из интернета или чат-бота?": "non_copy_tasks",
        "Как часто вы используете ИИ для оптимизации своего кода, а не для его полного написания с нуля?": "ai_for_optimization",
        "Тратите ли вы свободное время на изучение новых технологий, чтобы оставаться конкурентоспособным?": "learning_new_tech",
    }
    return df.rename(columns=mapping)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = df["timestamp"].astype(str)

    age_map = {
        "16": 16,
        "17": 17,
        "18": 18,
        "19": 19,
        "20": 20,
        "Больше 20": 21,
    }
    df["age"] = df["age"].astype(str).str.strip().replace(age_map)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    df["gender"] = df["gender"].astype(str).str.strip()

    profession_map = {
        "Да": 5,
        "50/50": 3,
        "Трудно ответить": 2,
        "Нет": 1,
    }
    df["profession_like"] = df["profession_like"].astype(str).str.strip().replace(profession_map)
    df["profession_like"] = pd.to_numeric(df["profession_like"], errors="coerce")

    df["projects_last_year"] = (
        df["projects_last_year"]
        .astype(str)
        .str.strip()
        .replace({"Нечего": "0", "nan": np.nan, "": np.nan})
    )
    df["projects_last_year"] = pd.to_numeric(df["projects_last_year"], errors="coerce")

    numeric_cols = [
        "ml_interest",
        "fear_replaced",
        "pressure_from_ai",
        "theory_meaninglessness",
        "ai_dependency",
        "self_coding_skill",
        "code_understanding",
        "non_copy_tasks",
        "ai_for_optimization",
        "learning_new_tech",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["digital_anxiety_index"] = df[
        ["fear_replaced", "pressure_from_ai", "theory_meaninglessness", "ai_dependency"]
    ].mean(axis=1)

    df["adaptability_index"] = df[
        ["self_coding_skill", "code_understanding", "non_copy_tasks", "learning_new_tech"]
    ].mean(axis=1)

    df["career_activity_index"] = df[
        ["ml_interest", "projects_last_year", "ai_for_optimization"]
    ].mean(axis=1)

    return df


def save_basic_tables(df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(TABLES_DIR, "cleaned_dataset.csv"), index=False, encoding="utf-8-sig")

    summary = df.describe(include="all").T
    summary.to_csv(os.path.join(TABLES_DIR, "feature_summary.csv"), encoding="utf-8-sig")

    missing = df.isna().sum().sort_values(ascending=False).reset_index()
    missing.columns = ["feature", "missing_count"]
    missing.to_csv(os.path.join(TABLES_DIR, "missing_values.csv"), index=False, encoding="utf-8-sig")


def plot_missing_values(df: pd.DataFrame):
    missing = df.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(12, 5))
    sns.barplot(x=missing.index, y=missing.values)
    plt.xticks(rotation=75, ha="right")
    plt.title("Пропуски по признакам")
    plt.ylabel("Количество пропусков")
    plt.xlabel("Признак")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_missing_values.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_histograms(df: pd.DataFrame, numeric_features: list):
    n = len(numeric_features)
    rows = int(np.ceil(n / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(18, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(numeric_features):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=8)
        axes[i].set_title(col)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Распределения числовых признаков", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_histograms.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_heatmap(df: pd.DataFrame, numeric_features: list):
    corr = df[numeric_features].corr()
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Тепловая карта корреляций")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()


def build_preprocessor(numeric_features: list, categorical_features: list):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def evaluate_kmeans(X, k_range=range(2, 6)):
    inertias = []
    silhouettes = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    return inertias, silhouettes, best_k


def plot_elbow(k_range, inertias):
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), inertias, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Количество кластеров (k)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_elbow.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_silhouette(k_range, silhouettes):
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), silhouettes, marker="o")
    plt.title("Silhouette Score")
    plt.xlabel("Количество кластеров (k)")
    plt.ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_silhouette.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_dendrogram(X):
    linked = linkage(X, method="ward")
    plt.figure(figsize=(12, 6))
    dendrogram(linked)
    plt.title("Dendrogram (Hierarchical Clustering)")
    plt.xlabel("Наблюдения")
    plt.ylabel("Расстояние")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_dendrogram.png"), dpi=300, bbox_inches="tight")
    plt.close()


def name_clusters(profile_df: pd.DataFrame) -> dict:
    names = {}
    score = (
        profile_df["adaptability_index"] * 0.45
        + profile_df["career_activity_index"] * 0.30
        - profile_df["digital_anxiety_index"] * 0.25
    ).sort_values(ascending=False)

    ordered = score.index.tolist()

    label_pool = [
        "Уверенные практики",
        "Адаптивные исследователи",
        "Тревожные зависимые от ИИ",
        "Неопределившиеся студенты",
        "Осторожные новички",
    ]

    for i, cluster_id in enumerate(ordered):
        names[cluster_id] = label_pool[i] if i < len(label_pool) else f"Кластер {cluster_id}"

    return names


def reduce_dimensions(X):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    perplexity = min(5, max(2, X.shape[0] - 1))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    X_tsne = tsne.fit_transform(X)

    return X_pca, X_tsne, pca


def plot_clusters_pca(X_pca, labels, title, filename, cluster_names=None):
    plot_df = pd.DataFrame({
        "PCA1": X_pca[:, 0],
        "PCA2": X_pca[:, 1],
        "cluster": labels
    })

    if cluster_names:
        plot_df["cluster_name"] = plot_df["cluster"].map(cluster_names)
        hue_col = "cluster_name"
    else:
        hue_col = "cluster"

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=plot_df, x="PCA1", y="PCA2", hue=hue_col, s=100)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()


def plot_clusters_tsne(X_tsne, kmeans_labels, hier_labels, kmeans_names=None, hier_names=None):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    df1 = pd.DataFrame({"x": X_tsne[:, 0], "y": X_tsne[:, 1], "cluster": kmeans_labels})
    df2 = pd.DataFrame({"x": X_tsne[:, 0], "y": X_tsne[:, 1], "cluster": hier_labels})

    if kmeans_names:
        df1["cluster_name"] = df1["cluster"].map(kmeans_names)
        sns.scatterplot(data=df1, x="x", y="y", hue="cluster_name", s=100, ax=axes[0])
    else:
        sns.scatterplot(data=df1, x="x", y="y", hue="cluster", s=100, ax=axes[0])

    if hier_names:
        df2["cluster_name"] = df2["cluster"].map(hier_names)
        sns.scatterplot(data=df2, x="x", y="y", hue="cluster_name", s=100, ax=axes[1])
    else:
        sns.scatterplot(data=df2, x="x", y="y", hue="cluster", s=100, ax=axes[1])

    axes[0].set_title("t-SNE | K-Means")
    axes[1].set_title("t-SNE | Hierarchical")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "09_tsne.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_pca_biplot(X_pca, pca, labels, feature_names, cluster_names, filename="13_pca_biplot.png"):
    plt.figure(figsize=(12, 8))

    plot_df = pd.DataFrame({
        "PCA1": X_pca[:, 0],
        "PCA2": X_pca[:, 1],
        "cluster": labels
    })
    plot_df["cluster_name"] = plot_df["cluster"].map(cluster_names)

    sns.scatterplot(data=plot_df, x="PCA1", y="PCA2", hue="cluster_name", s=100)

    loadings = pca.components_.T
    top_n = min(8, len(feature_names))

    importance = np.sum(np.abs(loadings[:, :2]), axis=1)
    top_idx = np.argsort(importance)[-top_n:]

    for i in top_idx:
        plt.arrow(
            0, 0,
            loadings[i, 0] * 5,
            loadings[i, 1] * 5,
            color="black",
            alpha=0.7,
            head_width=0.08
        )
        plt.text(
            loadings[i, 0] * 5.2,
            loadings[i, 1] * 5.2,
            feature_names[i],
            fontsize=9
        )

    plt.title("PCA biplot")
    plt.axhline(0, color="gray", lw=0.8, ls="--")
    plt.axvline(0, color="gray", lw=0.8, ls="--")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()


def plot_cluster_profiles(profile_df_named):
    plt.figure(figsize=(12, 6))
    plot_df = profile_df_named[
        ["cluster_name", "digital_anxiety_index", "adaptability_index", "career_activity_index"]
    ].melt(id_vars="cluster_name", var_name="metric", value_name="value")

    sns.barplot(data=plot_df, x="cluster_name", y="value", hue="metric")
    plt.title("Профили кластеров по индексам")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "10_cluster_profiles.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_boxplots_by_cluster(df_clustered):
    features = [
        "digital_anxiety_index",
        "adaptability_index",
        "career_activity_index",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, feature in zip(axes, features):
        sns.boxplot(data=df_clustered, x="cluster_name", y=feature, ax=ax)
        ax.set_title(feature)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "11_boxplots_by_cluster.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_cluster_sizes(df_clustered):
    counts = df_clustered["cluster_name"].value_counts().reset_index()
    counts.columns = ["cluster_name", "count"]

    plt.figure(figsize=(9, 5))
    sns.barplot(data=counts, x="cluster_name", y="count")
    plt.title("Размеры кластеров")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "12_cluster_sizes.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("Загрузка данных...")
    df = load_dataset(INPUT_PATH)
    df = rename_columns(df)
    df = clean_data(df)

    save_basic_tables(df)

    numeric_features = [
        "age",
        "profession_like",
        "ml_interest",
        "fear_replaced",
        "pressure_from_ai",
        "theory_meaninglessness",
        "ai_dependency",
        "self_coding_skill",
        "code_understanding",
        "projects_last_year",
        "non_copy_tasks",
        "ai_for_optimization",
        "learning_new_tech",
        "digital_anxiety_index",
        "adaptability_index",
        "career_activity_index",
    ]

    categorical_features = ["gender"]

    plot_missing_values(df)
    plot_histograms(df, numeric_features)
    plot_heatmap(df, numeric_features)

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X = preprocessor.fit_transform(df[numeric_features + categorical_features])

    if hasattr(X, "toarray"):
        X = X.toarray()

    k_range = range(2, 6)
    inertias, silhouettes, best_k = evaluate_kmeans(X, k_range)
    plot_elbow(k_range, inertias)
    plot_silhouette(k_range, silhouettes)

    print(f"Лучшее k по silhouette: {best_k}")

    plot_dendrogram(X)

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    hier = AgglomerativeClustering(n_clusters=best_k, linkage="ward")

    kmeans_labels = kmeans.fit_predict(X)
    hier_labels = hier.fit_predict(X)

    df_clustered = df.copy()
    df_clustered["kmeans_cluster"] = kmeans_labels
    df_clustered["hier_cluster"] = hier_labels

    profile_df = (
        df_clustered.groupby("kmeans_cluster")[
            ["digital_anxiety_index", "adaptability_index", "career_activity_index"]
        ]
        .mean()
    )

    cluster_names = name_clusters(profile_df)
    df_clustered["cluster_name"] = df_clustered["kmeans_cluster"].map(cluster_names)

    profile_df_named = (
        df_clustered.groupby(["kmeans_cluster", "cluster_name"])[
            ["digital_anxiety_index", "adaptability_index", "career_activity_index"]
        ]
        .mean()
        .reset_index()
        .sort_values("kmeans_cluster")
    )

    X_pca, X_tsne, pca = reduce_dimensions(X)

    plot_clusters_pca(
        X_pca,
        kmeans_labels,
        "K-Means | PCA",
        "07_kmeans_pca.png",
        cluster_names
    )

    hier_cluster_names = {i: f"Hier Cluster {i}" for i in np.unique(hier_labels)}
    plot_clusters_pca(
        X_pca,
        hier_labels,
        "Hierarchical | PCA",
        "08_hierarchical_pca.png",
        hier_cluster_names
    )

    plot_clusters_tsne(X_tsne, kmeans_labels, hier_labels, cluster_names, hier_cluster_names)

    feature_names_after_transform = []
    feature_names_after_transform.extend(numeric_features)

    ohe = preprocessor.named_transformers_["cat"]["onehot"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    feature_names_after_transform.extend(cat_names)

    plot_pca_biplot(
        X_pca=X_pca,
        pca=pca,
        labels=kmeans_labels,
        feature_names=feature_names_after_transform,
        cluster_names=cluster_names,
        filename="13_pca_biplot.png"
    )

    plot_cluster_profiles(profile_df_named)
    plot_boxplots_by_cluster(df_clustered)
    plot_cluster_sizes(df_clustered)

    cluster_sizes = (
        df_clustered["cluster_name"]
        .value_counts()
        .reset_index()
    )
    cluster_sizes.columns = ["cluster_name", "count"]

    cluster_profiles = (
        df_clustered.groupby("cluster_name")[
            [
                "digital_anxiety_index",
                "adaptability_index",
                "career_activity_index",
                "ml_interest",
                "self_coding_skill",
                "code_understanding",
                "projects_last_year",
            ]
        ]
        .mean()
        .reset_index()
    )

    cluster_sizes.to_csv(os.path.join(TABLES_DIR, "cluster_sizes.csv"), index=False, encoding="utf-8-sig")
    cluster_profiles.to_csv(os.path.join(TABLES_DIR, "cluster_profiles.csv"), index=False, encoding="utf-8-sig")
    df_clustered.to_csv(os.path.join(TABLES_DIR, "students_clustered.csv"), index=False, encoding="utf-8-sig")

    print("Готово.")
    print(f"Графики сохранены в: {PLOTS_DIR}")
    print(f"Таблицы сохранены в: {TABLES_DIR}")


if __name__ == "__main__":
    main()