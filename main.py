import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    silhouette_score,
    calinski_harabasz_score
)

st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

df = pd.read_csv("cleaned_student_data.csv")

st.title("Student Performance Analytics Dashboard")
st.write("Analysis of student academic performance")

# BASIC METRICS
col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Final Marks", round(df["G3"].mean(), 2))
col3.metric("Highest Final Marks", df["G3"].max())

st.divider()

# MARKS DISTRIBUTION
st.subheader("Final Marks Distribution")

fig, ax = plt.subplots()
sns.histplot(df["G3"], bins=10, kde=True, ax=ax)
ax.set_xlabel("Final Marks")
ax.set_ylabel("Number of Students")
st.pyplot(fig)
plt.close(fig)

# STUDY TIME ANALYSIS
st.subheader("Study Time vs Final Marks")

fig, ax = plt.subplots()
sns.boxplot(x="studytime", y="G3", data=df, ax=ax)
st.pyplot(fig)
plt.close(fig)

# CORRELATION
st.subheader("Performance Correlation")

fig, ax = plt.subplots(figsize=(8, 5))

sns.heatmap(
    df[["age", "studytime", "failures", "absences",
        "G1", "G2", "G3"]].corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)
plt.close(fig)

# GENDER PIE CHART
st.subheader("Student Distribution by Gender")

fig, ax = plt.subplots()

df["sex"].value_counts().plot.pie(
    autopct="%1.1f%%",
    ax=ax
)

ax.set_ylabel("")
st.pyplot(fig)
plt.close(fig)

# BOX PLOT
st.subheader("Final Marks by Gender")

fig, ax = plt.subplots()
sns.boxplot(x="sex", y="G3", data=df, ax=ax)
st.pyplot(fig)
plt.close(fig)

# SCATTER PLOT
st.subheader("First Period Marks vs Final Marks")

fig, ax = plt.subplots()
sns.scatterplot(x="G1", y="G3", data=df, ax=ax)
ax.set_xlabel("First Period Marks")
ax.set_ylabel("Final Marks")
st.pyplot(fig)
plt.close(fig)

# MACHINE LEARNING
st.header("Machine Learning Model Comparison")

X = df[["age", "studytime", "failures", "absences", "G1", "G2"]]
y = (df["G3"] >= 10).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# SCALING
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# MODELS
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []
roc_data = {}

# MODEL TRAINING AND EVALUATION
for name, model in models.items():

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

    roc_data[name] = probabilities

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

    # CONFUSION MATRIX
    st.subheader(name + " - Confusion Matrix")

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

# ROC-AUC CURVE
st.subheader("ROC-AUC Curve")

fig, ax = plt.subplots()

for name, probabilities in roc_data.items():

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    auc = roc_auc_score(y_test, probabilities)

    ax.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.2f})"
    )

ax.plot([0, 1], [0, 1], "--", label="Random Guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-AUC Comparison")
ax.legend()

st.pyplot(fig)
plt.close(fig)

# MODEL EVALUATION COMPARISON
st.subheader("Model Evaluation Comparison")

results_df = pd.DataFrame(results)

st.dataframe(results_df)

st.bar_chart(
    results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    ]
)

# K-MEANS CLUSTERING
st.header("Student Performance Clustering")

cluster_data = df[["studytime", "G1", "G2", "G3"]].copy()

cluster_scaler = StandardScaler()
scaled_data = cluster_scaler.fit_transform(cluster_data)

# ELBOW CURVE
st.subheader("Elbow Curve")

inertias = []
k_values = range(1, min(10, len(scaled_data)) + 1)

for k in k_values:

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    km.fit(scaled_data)
    inertias.append(km.inertia_)

fig, ax = plt.subplots()

ax.plot(list(k_values), inertias, marker="o")
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.set_title("Elbow Method")

st.pyplot(fig)
plt.close(fig)

# CREATE THREE CLUSTERS
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_data)

# CLUSTER EVALUATION
st.subheader("Clustering Evaluation Metrics")

ch_score = calinski_harabasz_score(
    scaled_data, df["Cluster"]
)

sil_score = silhouette_score(
    scaled_data, df["Cluster"]
)

col1, col2 = st.columns(2)

col1.metric("CH Index", round(ch_score, 2))
col2.metric("Silhouette Score", round(sil_score, 2))

# CLUSTER COUNTS
st.subheader("Students in Each Cluster")

st.write(df["Cluster"].value_counts().sort_index())

# CLUSTER GRAPH
st.subheader("Student Performance Clusters")

fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="G1",
    y="G3",
    hue="Cluster",
    palette="viridis",
    s=80,
    ax=ax
)

ax.set_xlabel("First Period Marks")
ax.set_ylabel("Final Marks")

st.pyplot(fig)
plt.close(fig)

st.success("K-Means Clustering Completed!")

# STUDENT INSIGHTS
st.header("Student Performance Insights")

average_marks = df["G3"].mean()
average_absences = df["absences"].mean()
average_studytime = df["studytime"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Average Final Marks", round(average_marks, 2))
col2.metric("Average Absences", round(average_absences, 2))
col3.metric("Average Study Time", round(average_studytime, 2))

st.subheader("Key Findings")

st.write("1. Average final marks:", round(average_marks, 2))
st.write("2. Average student absences:", round(average_absences, 2))
st.write("3. Average study time:", round(average_studytime, 2))
st.write("4. Total students analysed:", len(df))

st.success("Student Performance Analysis Completed!")
st.success("Dashboard loaded successfully!")
